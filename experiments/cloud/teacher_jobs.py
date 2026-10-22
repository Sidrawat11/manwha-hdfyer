"""Pure parts of the teacher upscale job: which pages, where their outputs go, what is left to do, how big it gets.

The generic parts (caps, deadline, offer picking, status log, formatting) moved to vastrun.plan; they are re-exported
here so existing callers keep working. No GPU, no network; tests in tests/test_cloud.py.
"""
import math, os

from vastrun.plan import (Budget, StatusLog, bar, disk_ok, eta_s, fmt_bytes, fmt_s, over_budget,  # noqa: F401
                          parse_deadline, pick_offer, remote_disk_gb, spend, to_download, upload_too_slow)

TRAIN_PREFIX, EXAM_PREFIX = "training-v3", "exams"


def stem(name):
    return os.path.splitext(os.path.basename(name))[0]


def jobs_from_manifests(train_manifest, exam_manifests):
    """One job per page: {"src": cbz path relative to the data root, "entry": name inside it, "out": output path}.

    Training pages (train_*.cbz and test.cbz) go to training-v3/<series label>/<chapter>/<page>.png, using the
    page's original chapter and page name; exam pages go to exams/<label>/<entry>.png. src is relative to
    data/training/v3 for training jobs ("training/" prefix) and to data/exams for exam jobs ("exams/" prefix).
    """
    jobs = []
    sets = list(train_manifest["train"].items()) + [("test.cbz", train_manifest["test"])]
    for cbz, entries in sets:
        for e in entries:
            jobs.append({"src": f"training/{cbz}", "entry": e["entry"],
                         "out": f"{TRAIN_PREFIX}/{e['series_label']}/{stem(e['cbz'])}/{stem(e['page'])}.png"})
    for label in sorted(exam_manifests):
        for e in exam_manifests[label]["test"]:
            jobs.append({"src": f"exams/{label}/test.cbz", "entry": e["entry"], "out": f"{EXAM_PREFIX}/{label}/{stem(e['entry'])}.png"})
    outs = [j["out"] for j in jobs]
    dup = sorted({o for o in outs if outs.count(o) > 1})
    if dup:
        raise ValueError(f"two pages map to the same output: {dup[:3]}")
    return jobs


def page_counts(jobs):
    """{"training-v3": {"L1": n, ...}, "exams": {"A": n, ...}}"""
    counts = {}
    for j in jobs:
        top, label = j["out"].split("/")[:2]
        counts.setdefault(top, {}).setdefault(label, 0)
        counts[top][label] += 1
    return counts


def pending(jobs, local_sizes):
    """Jobs whose output is not already downloaded (a zero-byte file counts as missing)."""
    return [j for j in jobs if local_sizes.get(j["out"], 0) <= 0]


def smoke_pick(jobs, n):
    """n jobs spread evenly over the list, so a smoke run touches every set."""
    if n >= len(jobs):
        return list(jobs)
    return [jobs[round(k * (len(jobs) - 1) / (n - 1))] for k in range(n)] if n > 1 else jobs[:1]


def estimate_bytes(sample, input_pixels):
    """Output size for pages with the given input pixel counts, from sample (input pixels, output PNG bytes) pairs."""
    px = sum(p for p, _ in sample)
    if not px:
        raise ValueError("empty sample")
    per_px = sum(b for _, b in sample) / px
    return int(math.ceil(per_px * sum(input_pixels)))
