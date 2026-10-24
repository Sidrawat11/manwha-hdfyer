"""Exp 23, step 2: the finished teacher, the training targets of a QAT run with the finish baked into the model.

Applies the exact Exp 21 finish, production's own code (hdfyer.render.finish: sharpen(amount=SHARPEN_AMOUNT,
radius=SHARPEN_RADIUS) then cleanup_near_black(15), no encode), to the 548 TRAINING teacher pages:

    data/teacher/ultrasharp-2x/training-v3/<series>/<chapter>/<page>.png
 -> data/teacher/ultrasharp-2x-finished/training-v3/<series>/<chapter>/<page>.png   (lossless PNG)

The page list is Exp 22's (experiments/exp22/qat.py training_jobs: data/training/v3/manifest.json "train"). Never
the 30 test pages (scoring finishes those itself, in the bank) and never the exam pages. Writes manifest.json there:
the settings, the sha256 of the finish code and of this script, the git commit, and every page's source and output
with the output's sha256. Resumable: a page whose output exists is skipped (writes are atomic).

    python experiments/exp23/finish_targets.py            # ~6 worker processes, 1 OpenCV thread each
"""
import argparse, hashlib, json, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor

import cv2
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "exp22"))
from hdfyer.render import finish  # noqa: E402
import qat  # noqa: E402  (Exp 22: training_jobs)

SRC = os.path.join(ROOT, "data/teacher/ultrasharp-2x")
DST = os.path.join(ROOT, "data/teacher/ultrasharp-2x-finished")
THRESHOLD = 15            # cleanup_near_black's default, as production calls it


def finished(img):
    """The Exp 21 finish exactly as production applies it (hdfyer.render.finish.finish_page minus the encode)."""
    return finish.cleanup_near_black(finish.sharpen(img, amount=finish.SHARPEN_AMOUNT, radius=finish.SHARPEN_RADIUS),
                                     THRESHOLD)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def work(src):
    cv2.setNumThreads(1)                       # the processes are the parallelism, as production's finishing workers
    dst = src.replace(SRC, DST, 1)
    if not os.path.exists(dst):
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        assert img is not None, src
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        ok, buf = cv2.imencode(".png", finished(img))
        assert ok, src
        with open(dst + ".tmp", "wb") as f:
            f.write(buf.tobytes())
        os.replace(dst + ".tmp", dst)
    return src, dst, sha256_file(dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    train, test = qat.training_jobs(ROOT)
    assert len(train) == 548 and len(test) == 30, (len(train), len(test))
    srcs = [png for _, _, png in train]
    test_pngs = {png for _, _, png in test}
    assert not test_pngs & set(srcs), "a test page is in the training list"
    assert all(s.startswith(os.path.join(SRC, "training-v3")) for s in srcs), "only training-v3 teacher pages"
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for src, dst, h in tqdm(ex.map(work, srcs, chunksize=2), total=len(srcs), desc="finishing teacher pages", unit="page"):
            rows.append({"source": os.path.relpath(src, ROOT), "output": os.path.relpath(dst, ROOT), "sha256": h})
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = {
        "name": "data/teacher/ultrasharp-2x-finished",
        "purpose": "Exp 23 targets: the Exp 21 finish baked into the teacher (QAT with the finish in the model)",
        "date": time.strftime("%Y-%m-%d %H:%M"), "git_commit": commit,
        "command": "python experiments/exp23/finish_targets.py",
        "source": "data/teacher/ultrasharp-2x/training-v3 (548 training pages of data/training/v3/manifest.json; no test, no exam pages)",
        "finish": {"function": "hdfyer.render.finish.sharpen then cleanup_near_black",
                   "sharpen": {"amount": finish.SHARPEN_AMOUNT, "radius": finish.SHARPEN_RADIUS, "lo": 6.0, "hi": 30.0},
                   "cleanup_near_black": {"threshold": THRESHOLD}, "opencv": cv2.__version__, "opencv_threads": 1},
        "code_sha256": {"hdfyer/render/finish.py": sha256_file(os.path.join(ROOT, "hdfyer/render/finish.py")),
                        "experiments/exp23/finish_targets.py": sha256_file(os.path.abspath(__file__))},
        "format": "PNG, lossless (cv2.imencode defaults), BGR 8-bit, same size as the source (2x)",
        "pages": len(rows), "seconds": round(time.time() - t0), "files": rows,
    }
    with open(os.path.join(DST, "manifest.json.tmp"), "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(os.path.join(DST, "manifest.json.tmp"), os.path.join(DST, "manifest.json"))
    print(f"{len(rows)} pages -> {DST} in {manifest['seconds']} s")


if __name__ == "__main__":
    main()
