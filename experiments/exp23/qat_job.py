"""Experiment 23 on a rented GPU: QAT fine-tune with the finish baked into the model (qat.py), as a vastrun job.

    python experiments/exp23/qat_job.py --dry-run                     # plan only; rents nothing
    python experiments/exp23/qat_job.py --smoke                       # small bank, 3 min of training, 3 test pages
    python experiments/exp23/qat_job.py --auto --gpus RTX_5090 --max-usd 3 --max-hours 4 --train-minutes 120

Exp 22's job (experiments/exp22/qat_job.py) with Exp 23's bank (outputs/exp23/bank, built on this machine by
qat.py bank: input patches, finished-teacher patches, r2 FP16 + finish patches; the 30 test pages with their finished
references) and Exp 22's best checkpoint as the starting point (uploaded as models/init_qat.pt). On the host: train
(checkpoints every 5 min), score every checkpoint's fake-quant INT8 model (no finish) on the 30 test pages against
r2 FP16 + finish, keep the best. Downloads qat_best.pt, scores.json, train_log.jsonl and qat.log into --out
(default outputs/exp23/cloud, smoke: outputs/exp23/cloud-smoke).

Renting, caps, host rotation, transfers, the live view, status.log/status.json and destroying the instance are
vastrun's (~/vastrun/README.md).
"""
import argparse, os, shlex, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "cloud"))
import vastrun
import vast

BANK = "outputs/exp23/bank"
INIT = "outputs/exp22/cloud/qat_best.pt"          # Exp 22's best QAT checkpoint
WEIGHTS = "models/hdfyer/hdfyer-2x-s-r2.pth"
REMOTE = "/workspace/q"
DELIVERABLES = ("qat_best.pt", "scores.json", "train_log.jsonl", "qat.log")


class QatJob(vastrun.Job):
    name, unit, work_phase = "hdfyer-qat-finish", "files", "train"
    fetch = DELIVERABLES
    packages = vast.BASE_PACKAGES

    def __init__(self, a):
        self.a = a
        self.remote_dir = REMOTE

    def outputs(self):
        return list(DELIVERABLES)

    def preflight(self, todo, out):
        for f in ("train_lr.npy", "train_hr.npy", "train_ref.npy"):
            if not os.path.exists(os.path.join(BANK, f)):
                sys.exit(f"no {BANK}/{f}: run python experiments/exp23/qat.py bank --out outputs/exp23 first")
        if not os.path.exists(INIT):
            sys.exit(f"no {INIT}: Exp 23 starts from Exp 22's best checkpoint")
        n = len([f for f in os.listdir(os.path.join(BANK, "test")) if f.endswith("_ref.png")])
        if n != 30:
            sys.exit(f"expected the 30 test pages in {BANK}/test, found {n}")

    def estimate_bytes(self, todo):
        return 20 << 20      # the best checkpoint (~2 MB) and logs

    def uploads(self, todo):
        files = {"code/qat.py": os.path.join(HERE, "qat.py"), "models/r2.pth": WEIGHTS, "models/init_qat.pt": INIT}
        test = os.path.join(BANK, "test")
        names = sorted(os.listdir(test))
        if self.a.smoke:
            keep = {f"{k:02d}" for k in range(3)}
            names = [n for n in names if n[:2] in keep]
            tmp = tempfile.mkdtemp(prefix="qat-smoke-")
            for f in ("train_lr", "train_hr", "train_ref"):        # the first 20 pages' patches
                arr = np.load(os.path.join(BANK, f + ".npy"), mmap_mode="r")[:20 * 40]
                np.save(os.path.join(tmp, f + ".npy"), arr)
                files[f"bank/{f}.npy"] = os.path.join(tmp, f + ".npy")
        else:
            for f in ("train_lr", "train_hr", "train_ref"):
                files[f"bank/{f}.npy"] = os.path.join(BANK, f + ".npy")
        files.update({f"bank/test/{n}": os.path.join(test, n) for n in names})
        return files

    def command(self, python, todo):
        a = self.a
        args = [f"{self.remote_dir}/code/qat.py", "all", "--bank", "bank", "--out", "run", "--final", "out",
                "--weights", "models/r2.pth", "--init", "models/init_qat.pt", "--progress", "progress.json", "--copy-log", "worker.log",
                "--lr", str(a.lr), "--r2-weight", str(a.r2_weight), "--batch", str(a.batch),
                "--ckpt-minutes", str(a.ckpt_minutes)]
        if a.smoke:
            args += ["--steps", "300", "--train-minutes", "3", "--calib-batches", "10", "--ckpt-minutes", "1"]
        else:
            args += ["--steps", str(a.steps), "--train-minutes", str(a.train_minutes)]
        return f"PYTHONUNBUFFERED=1 {shlex.quote(python)} " + " ".join(shlex.quote(x) for x in args) + " > worker.log 2>&1"

    def describe(self, prog):
        if not prog:
            return "Starting…"
        ph, d, t = prog.get("phase", ""), prog.get("done", 0), prog.get("total", 0)
        if ph == "training":
            return f"QAT step {d}/{t}"
        if ph.startswith("scoring"):
            return f"Scoring checkpoints: page {d}/{t}"
        return ph


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    vastrun.add_arguments(ap, gpus="RTX_5090", max_dph=1.5, max_usd=3.0, max_hours=4.0, image=vast.DEFAULT_IMAGE)
    ap.add_argument("--train-minutes", type=float, default=120)
    ap.add_argument("--steps", type=int, default=20000, help="upper bound; the worker fits the schedule to --train-minutes")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--r2-weight", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ckpt-minutes", type=float, default=5)
    a = ap.parse_args()
    os.chdir(ROOT)
    out = a.out or ("outputs/exp23/cloud-smoke" if a.smoke else "outputs/exp23/cloud")
    return vastrun.run(QatJob(a), a, out)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
