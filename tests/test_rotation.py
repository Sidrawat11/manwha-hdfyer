"""rotation: the teacher job on vastrun's stand-in vastai and ssh (no network, no GPU, no money).

The generic runner scenarios (resume, caps, deadline, Ctrl+C, every rotation rule) are vastrun's own tests; here the
teacher job definition is run through its own command line: its uploads, worker command, progress text, manifest and
status files. The worker is a fake that writes dummy PNGs; the size estimate is stubbed (no model).
"""

import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

CLOUD = Path(__file__).resolve().parent.parent / "experiments" / "cloud"

FAKE_WORKER = r'''import json, os, sys, time
jobs = json.load(open("jobs.json"))
p = {"phase": "loading model", "total": len(jobs), "done": 0, "skipped": 0, "batch": None}
def save():
    json.dump(p, open("progress.tmp", "w")); os.replace("progress.tmp", "progress.json")
save(); time.sleep(0.1); p["phase"] = "upscaling"
for j in jobs:
    assert os.path.exists(j["src"]), j["src"]
    dst = os.path.join("out", j["out"]); os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst + ".tmp.png", "wb").write(os.urandom(3000)); os.replace(dst + ".tmp.png", dst)
    p["done"] += 1
    if p["done"] == 2:
        p["batch"] = {"pages": 2, "max_diff": 0, "used": True}
    save(); time.sleep(0.02)
p["phase"] = "finished"; save()
'''


def _data(tmp: Path):
    """A tiny training set (2 CBZs, 6 pages) and one exam (2 pages), manifests as rebuild_datasets writes them."""
    rng = np.random.default_rng(3)
    train, exams = tmp / "training", tmp / "exams"
    (exams / "A").mkdir(parents=True); train.mkdir()
    def cbz(path, names):
        with zipfile.ZipFile(path, "w") as z:
            for n in names:
                z.writestr(n, cv2.imencode(".png", rng.integers(0, 255, (40, 30, 3), dtype=np.uint8))[1].tobytes())
    cbz(train / "train_L1.cbz", ["000.png", "001.png", "002.png"]); cbz(train / "test.cbz", ["000.png"])
    cbz(train / "train_L2.cbz", ["000.png", "001.png"]); cbz(exams / "A" / "test.cbz", ["000.png", "001.png"])
    e = lambda entry, label, ch, page: {"entry": entry, "series_label": label, "cbz": f"S/{ch}.cbz", "page": page}
    json.dump({"train": {"train_L1.cbz": [e(f"00{k}.png", "L1", "c1", f"p{k}.png") for k in range(3)],
                         "train_L2.cbz": [e(f"00{k}.png", "L2", "c2", f"p{k}.png") for k in range(2)]},
               "test": [e("000.png", "L1", "c9", "p0.png")]}, open(train / "manifest.json", "w"))
    json.dump({"test": [{"entry": "000.png"}, {"entry": "001.png"}]}, open(exams / "A" / "manifest.json", "w"))
    return train, exams


def checks() -> list[tuple[str, bool]]:
    sys.path.insert(0, str(CLOUD)); sys.path.insert(0, str(CLOUD.parent))
    import upscale_teacher as ut
    from vastrun.testing import StandIn, offer
    checks = []
    with tempfile.TemporaryDirectory() as tmp, StandIn(tmp) as s:
        tmp = Path(tmp)
        train, exams = _data(tmp)
        (tmp / "teacher_worker.py").write_text(FAKE_WORKER)
        (tmp / "model.pth").write_bytes(os.urandom(200_000))
        (tmp / "distill.py").write_text("# stand-in\n")
        s.patch(ut, TRAIN=str(train), EXAMS=str(exams), MODEL=str(tmp / "model.pth"), DISTILL=str(tmp / "distill.py"),
                REMOTE=str(s.remote), WORKER=str(tmp / "teacher_worker.py"),
                sample_sizes=lambda sample, sha, cache: [(1200, 3000)])

        r = s.run(None, [offer(1, 11), offer(2, 12)], {11: "slowup", 12: "ok"}, main=ut.main)
        out = tmp / "out"
        pngs = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.png"))
        checks.append(("teacher job: a slow upload drops the host, the next one finishes all 8 pages in the usual layout",
                       r["code"] == 0 and r["creates"] == ["1", "2"] and r["destroys"] == 2 and len(pngs) == 8
                       and "training-v3/L1/c1/p0.png" in pngs and "exams/A/001.png" in pngs
                       and "upload" in s.skips()["11"]["reason"] and s.skips()["11"]["project"] == "hdfyer-teacher"))
        m = json.load(open(out / "manifest.json"))
        last = m["runs"][-1]
        checks.append(("teacher job: manifest.json records both attempts, the dropped one and the finished one, as before",
                       len(m["runs"]) == 2 and m["runs"][0]["dropped"] and last["pages_downloaded"] == 8 and last["pages_left"] == 0
                       and last["pages_requested"] == 8 and "upscale" in last["phase_seconds"] and last["destroyed"]
                       and last["batching"] == {"pages": 2, "max_diff": 0, "used": True}
                       and m["page_counts"] == {"training-v3": {"L1": 4, "L2": 2}, "exams": {"A": 2}}))
        st = r["status_json"]
        checks.append(("teacher job: status.json ends DONE 8/8 pages with the dropped host; status.log ends with the DONE line",
                       st.get("final", "").startswith("DONE 8/8 pages downloaded") and st["pages_downloaded"] == 8
                       and st["pages_total"] == 8 and st["last_drop"]["machine_id"] == 11
                       and r["status"].strip().splitlines()[-1].split(" | ")[1].startswith("DONE")))
        checks.append(("teacher job: the live view showed the worker's progress and its batching choice",
                       "Strip batching on: largest difference from the unbatched path on 2 pages was 0 level(s)." in r["out"]))
        sent = json.load(open(s.remote / "jobs.json"))
        checks.append(("teacher job: the worker got all 8 pages, reading from the uploaded CBZs",
                       len(sent) == 8 and all(j["src"].startswith("in/") for j in sent)))

        r = s.run(None, [offer(3, 13)], {13: "ok"}, main=ut.main)
        checks.append(("teacher job: a second run with everything downloaded rents nothing",
                       r["code"] == 0 and r["creates"] == [] and "Nothing to do." in r["out"]))
    return checks
