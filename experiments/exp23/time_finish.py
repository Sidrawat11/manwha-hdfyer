"""Exp 23, step 1: what the finish (Exp 21: edge-masked USM 1.0 / r0.8 + cleanup_near_black) costs where it runs today,
so we know what baking it into the model saves.

Desktop (this machine): hdfyer.render.finish.sharpen + cleanup_near_black, exactly as production calls them (no
encode), on 40 stitched 2x r2 pages (data/student/hdfyer-2x-s-r2-raw/training-v3, production's digest without the
finish). Median of 3 passes per page, at production's setting (1 OpenCV thread per finishing worker) and at OpenCV's
default thread count. Per strip = the page's time scaled to one strip's pixels: a desktop strip is 512 input rows
(1024 output rows), an app strip 384 input rows (768 output rows).

Mobile (from existing logs, no tablet): HDFyer-Mobile's Phase 0b GPU run of the 20 exam pages
(outputs/phase0b/gpu_pages_results.json: the Kotlin finish on 4 CPU threads, Tab S10+, no reader running).

    python experiments/exp23/time_finish.py   -> experiments/exp23/finish_cost.json
"""
import glob, json, os, statistics, sys, time

import cv2
import numpy as np
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from hdfyer.render import finish  # noqa: E402

MOBILE = os.path.expanduser("~/HDFyer-Mobile/outputs/phase0b/gpu_pages_results.json")
OUT = os.path.join(HERE, "finish_cost.json")


def run_finish(page):
    return finish.cleanup_near_black(finish.sharpen(page, amount=finish.SHARPEN_AMOUNT, radius=finish.SHARPEN_RADIUS))


def desktop(pages, threads):
    cv2.setNumThreads(threads)
    rows = []
    for p in tqdm(pages, desc=f"desktop finish, OpenCV threads={threads or 'default'}", unit="page"):
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        times = []
        for _ in range(3):
            t0 = time.perf_counter(); run_finish(img); times.append((time.perf_counter() - t0) * 1000)
        h, w = img.shape[:2]
        rows.append({"ms": statistics.median(times), "mpx": h * w / 1e6, "w": w, "h": h})
    ms = [r["ms"] for r in rows]
    per_mpx = statistics.median(r["ms"] / r["mpx"] for r in rows)
    w = statistics.median(r["w"] for r in rows)
    return {"pages": len(rows), "page_ms_median": round(statistics.median(ms), 1), "page_ms_p90": round(sorted(ms)[int(len(ms) * 0.9)], 1),
            "ms_per_2x_mpx": round(per_mpx, 1), "page_2x_mpx_median": round(statistics.median(r["mpx"] for r in rows), 2),
            "desktop_strip_ms": round(per_mpx * w * 1024 / 1e6, 1), "app_strip_ms": round(per_mpx * w * 768 / 1e6, 1)}


def mobile():
    d = json.load(open(MOBILE))
    P = d["pages"]
    fin = [p["finish_ms"] for p in P]; up = [p["upscale_ms"] for p in P]
    mpx = [p["width"] * p["height"] * 4 / 1e6 for p in P]
    runs = [len(p["strip_ms"]) for p in P]
    return {"source": "HDFyer-Mobile outputs/phase0b/gpu_pages_results.json (Kotlin finish, 4 threads, Tab S10+)",
            "backend": d["backend"], "pages": len(P), "page_ms_median": statistics.median(fin), "page_ms_max": max(fin),
            "ms_per_2x_mpx": round(statistics.median(f / m for f, m in zip(fin, mpx)), 1),
            "per_model_run_ms": round(statistics.median(f / r for f, r in zip(fin, runs)), 1),
            "share_of_page_time": round(sum(fin) / (sum(fin) + sum(up)), 3),
            "upscale_ms_median": statistics.median(up)}


def main():
    pages = sorted(glob.glob(os.path.join(ROOT, "data/student/hdfyer-2x-s-r2-raw/training-v3/**/*.png"), recursive=True))
    pages = pages[:: max(1, len(pages) // 40)][:40]
    out = {"finish": "hdfyer.render.finish: sharpen(amount=%s, radius=%s) + cleanup_near_black(15)" % (finish.SHARPEN_AMOUNT, finish.SHARPEN_RADIUS),
           "desktop_production_1_thread": desktop(pages, 1), "desktop_opencv_default_threads": desktop(pages, 0),
           "cpu": os.cpu_count()}
    if os.path.exists(MOBILE):
        out["mobile_gpu_engine"] = mobile()
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
