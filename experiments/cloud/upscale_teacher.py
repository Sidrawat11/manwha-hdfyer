"""Upscales the training set and the exams with the teacher on a rented GPU and brings the PNGs home.

4x-UltraSharp, then a Lanczos half to 2x: the same load_model / run_model / half() / fp16 as distill.py's teacher
stage (the worker imports them from distill.py), so these targets match what training used.

    python experiments/cloud/upscale_teacher.py --smoke              # 10 pages, into data/teacher/ultrasharp-2x-smoke/
    python experiments/cloud/upscale_teacher.py --max-usd 10         # everything, into data/teacher/ultrasharp-2x/
    python experiments/cloud/upscale_teacher.py --dry-run            # plan, size estimate and disk check only; rents nothing
    python experiments/cloud/upscale_teacher.py --auto --max-usd 10 --deadline 23:30   # unattended, rotating bad hosts

Output: <out>/training-v3/<series label>/<chapter>/<page>.png, <out>/exams/<label>/<page>.png, <out>/manifest.json.

This file is the job definition; renting, transfers, caps, host rotation, the live view and the status files are
vastrun's (~/vastrun, README: the cloud playbook). Before renting it upscales 5 pages on this machine to estimate the
output size, and refuses if free disk is below 1.5x that. Resumable: pages already downloaded are not sent again; the
worker skips outputs it already has; a copy cut off half-way is fetched again. --max-usd and --max-hours stop the
upscaling early enough to download what is done. The instance is destroyed at the end, on any error, and on Ctrl+C
(the first Ctrl+C while upscaling stops the worker and downloads the finished pages first; a second one destroys at once).

--auto (unattended): no prompt; a bad host is destroyed, its machine added to the global skip list
(~/.config/vastrun/skip_machines.json, shared by every project, with reason and date) and the next offer rented, up to
--max-attempts. Bad = still loading after 6 min, ssh not up 3 min after running, upload under --min-upload-mbps over
its first 30 s, or upscale progress unchanged for 3 min (finished pages are downloaded first). --max-usd and
--max-hours cover all hosts together (hourly price plus per-GB traffic); after --deadline no new host is rented and the
current one downloads what is done. Locations matching --skip-geo (default New Mexico) are never rented.
<out>/status.log gets a line every minute and on every phase change or drop, <out>/status.json the latest state; the
last line is DONE or FAILED with a summary.
"""
import argparse, hashlib, io, json, os, shlex, sys, tempfile, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import vastrun
from vastrun.runner import free_bytes, local_sizes as _local_sizes
import vast
import teacher_jobs as tj
from outputs import output_dir

TRAIN, EXAMS = "data/training/v3", "data/exams"
MODEL = "models/4x-UltraSharp.pth"
DISTILL = "experiments/exp16/distill.py"
REMOTE = "/workspace/m"
SAMPLE_PAGES = 5
WORKER = os.path.join(HERE, "teacher_worker.py")
FETCH = ("*.png",)


# ---------------------------------------------------------------- local planning
def load_jobs():
    train = json.load(open(os.path.join(TRAIN, "manifest.json")))
    exams = {l: json.load(open(os.path.join(EXAMS, l, "manifest.json")))
             for l in sorted(os.listdir(EXAMS)) if os.path.isfile(os.path.join(EXAMS, l, "manifest.json"))}
    return tj.jobs_from_manifests(train, exams)


def local_src(src):
    top, rest = src.split("/", 1)
    return os.path.join(TRAIN if top == "training" else EXAMS, rest)


def local_sizes(out):
    return _local_sizes(out, FETCH)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def input_pixels(jobs):
    from PIL import Image
    px = []
    by_src = {}
    for j in jobs:
        by_src.setdefault(j["src"], []).append(j)
    for src, js in by_src.items():
        with zipfile.ZipFile(local_src(src)) as z:
            for j in js:
                w, h = Image.open(io.BytesIO(z.read(j["entry"]))).size
                px.append(w * h)
    return px


def sample_sizes(sample, model_sha, cache_path):
    """(input pixels, output PNG bytes) for the sample pages, upscaled here with the same code; cached by model + pages."""
    key = {"model_sha256": model_sha, "pages": [j["out"] for j in sample]}
    if os.path.exists(cache_path):
        c = json.load(open(cache_path))
        if c.get("key") == key:
            return [tuple(x) for x in c["sizes"]]
    import torch
    if not torch.cuda.is_available():
        os.environ["EXP16_DEVICE"] = "cpu"  # slow (minutes) but the size comes out the same
    sys.path.insert(0, os.path.dirname(os.path.join(ROOT, DISTILL)))
    import cv2, numpy as np
    import distill as d
    torch.backends.cudnn.benchmark = d.DEV == "cuda"
    teacher = d.load_model(os.path.join(ROOT, MODEL))
    sizes = []
    for k, j in enumerate(sample, 1):
        print(f"  sample page {k}/{len(sample)}", end="\r", flush=True)
        with zipfile.ZipFile(local_src(j["src"])) as z:
            img = cv2.imdecode(np.frombuffer(z.read(j["entry"]), np.uint8), cv2.IMREAD_COLOR)
        ok, png = cv2.imencode(".png", d.half(d.run_model(teacher, img)), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        sizes.append((img.shape[0] * img.shape[1], len(png)))
    print("\r" + " " * 40 + "\r", end="")
    del teacher; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    json.dump({"key": key, "sizes": sizes}, open(cache_path, "w"))
    return sizes


def upload_inputs(todo, tmp):
    """{arcname: local path} for the CBZs to upload. A CBZ of which only some pages are needed (smoke run, resume)
    is replaced by a small one holding just those entries, byte for byte."""
    files = {}
    for src in sorted({j["src"] for j in todo}):
        need = {j["entry"] for j in todo if j["src"] == src}
        with zipfile.ZipFile(local_src(src)) as z:
            if need >= {n for n in z.namelist()}:
                files[f"in/{src}"] = local_src(src); continue
            path = os.path.join(tmp, src.replace("/", "_"))
            with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as w:
                for n in sorted(need):
                    w.writestr(n, z.read(n))
        files[f"in/{src}"] = path
    return files


# ---------------------------------------------------------------- the job
class TeacherJob(vastrun.Job):
    """One output PNG per page; the worker (teacher_worker.py) writes progress.json as it goes."""
    name, unit, fetch, work_phase = "hdfyer-teacher", "pages", FETCH, "upscale"
    packages = vast.BASE_PACKAGES

    def __init__(self, jobs, batch):
        self.jobs, self.batch = jobs, batch
        self.by_out = {j["out"]: j for j in jobs}
        self.remote_dir = REMOTE
        self.model_sha, self.est_per_px, self.batch_note = None, 0.0, None

    def outputs(self):
        return [j["out"] for j in self.jobs]

    def todo_jobs(self, todo):
        return [self.by_out[o] for o in todo]

    def preflight(self, todo, out):
        """Output size from SAMPLE_PAGES pages upscaled here; refuses below 1.5x that in free disk."""
        self.model_sha = sha256(MODEL)
        print(f"Estimating output size from {SAMPLE_PAGES} pages upscaled here...", flush=True)
        sample = sample_sizes(tj.smoke_pick(self.jobs, SAMPLE_PAGES), self.model_sha, os.path.join(out, ".estimate.json"))
        px = input_pixels(self.todo_jobs(todo))
        est = tj.estimate_bytes(sample, px)
        self.est_per_px = est / max(1, sum(px))
        free = free_bytes(out)
        print(f"  expected download {tj.fmt_bytes(est)}; free here {tj.fmt_bytes(free)}")
        if not tj.disk_ok(free, est):
            sys.exit(f"Refusing: need at least 1.5x the expected size ({tj.fmt_bytes(1.5 * est)}) free at {out}.")

    def estimate_bytes(self, todo):
        return self.est_per_px * sum(input_pixels(self.todo_jobs(todo)))

    def uploads(self, todo):
        jobs = self.todo_jobs(todo)
        files = upload_inputs(jobs, tempfile.mkdtemp(prefix="teacher-in-"))
        jobs_file = os.path.join(tempfile.mkdtemp(), "jobs.json")
        json.dump([{**j, "src": f"in/{j['src']}"} for j in jobs], open(jobs_file, "w"))
        files.update({"models/4x-UltraSharp.pth": MODEL, "code/distill.py": DISTILL,
                      "code/teacher_worker.py": WORKER, "jobs.json": jobs_file})
        return files

    def command(self, python, todo):
        return (f"PYTHONUNBUFFERED=1 {shlex.quote(python)} code/teacher_worker.py --jobs jobs.json "
                f"--model models/4x-UltraSharp.pth --out out --batch {self.batch} > worker.log 2>&1")

    def describe(self, prog):
        if not prog or prog["phase"] == "loading model":
            return "Loading UltraSharp on the server…"
        done, total = prog["done"], prog["total"]
        if done >= total:
            return "Upscaling done"
        what = "checking strip batching on" if prog["phase"] == "checking batching" else "with UltraSharp"
        return f"Upscaling page {done + 1}/{total} {what}"

    def note(self, prog):
        b = prog.get("batch")
        if b and "used" in b:
            self.batch_note = b
            return (f"Strip batching {'on' if b['used'] else 'off'}: largest difference from the unbatched path "
                    f"on {b['pages']} pages was {b['max_diff']} level(s).")
        return None

    def attempt_ended(self, run, out):
        run["batching"] = self.batch_note
        write_manifest(out, self.jobs, self.model_sha, run)


def write_manifest(out, jobs, model_sha, run):
    path = os.path.join(out, "manifest.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    have = local_sizes(out)
    present = [j for j in jobs if have.get(j["out"], 0) > 0]
    runs = old.get("runs", []) + [run]
    output_dir(out, **{
        "model": {"file": MODEL, "sha256": model_sha, "bytes": os.path.getsize(MODEL)},
        "precision": "fp16: spandrel model .half(), input /255 in fp16, output clamped, rounded to uint8 (distill.py load_model/to_t/from_t)",
        "method": "4x model on 512-row strips with 32-row overlap, linear blend; then cv2 INTER_LANCZOS4 to (w//2, h//2); "
                  "PNG compression 1 (distill.py run_model/half)",
        "layout": "training-v3/<series label>/<chapter>/<page>.png, exams/<label>/<page>.png",
        "python": run.get("python") or old.get("python"), "torch": run.get("torch") or old.get("torch"),
        "torchvision": run.get("torchvision") or old.get("torchvision"),
        "page_counts_expected": tj.page_counts(jobs), "page_counts": tj.page_counts(present),
        "bytes": sum(have.get(j["out"], 0) for j in present),
        "minutes_total": round(sum(r.get("minutes", 0) for r in runs), 1),
        "cost_usd_total": round(sum(r.get("cost_usd", 0) for r in runs), 2),
        "runs": runs,
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    vastrun.add_arguments(ap, gpus="H200,H200_NVL,H100_SXM,H100_NVL", max_dph=4.5, max_usd=10.0, max_hours=3.0,
                          image=vast.DEFAULT_IMAGE)
    ap.add_argument("--batch", choices=["auto", "on", "off"], default="auto",
                    help="strip batching: auto = used only if within 1 level of the unbatched path on the first 5 pages")
    a = ap.parse_args()
    os.chdir(ROOT)
    out = a.out or ("data/teacher/ultrasharp-2x-smoke" if a.smoke else "data/teacher/ultrasharp-2x")
    jobs = load_jobs()
    if a.smoke:
        jobs = tj.smoke_pick(jobs, 10)
    return vastrun.run(TeacherJob(jobs, a.batch), a, out)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)  # the instance is already destroyed by then (see the finally in vastrun.runner.attempt)
