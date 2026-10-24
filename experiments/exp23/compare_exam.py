"""Exp 23, after the cloud run: can the new model's RAW output (finish baked in, no finish applied) replace
Exp 22 QAT + the CPU finish? On M4/M5's 20 exam pages (evaluation only; never used for training or calibration).

Inputs, all stitched 2x pages cut as the app cuts them (raw RGB .pre.rgb, HDFyer-Mobile's layout):
  GPU FP16      ~/HDFyer-Mobile/outputs/phase0b/device/gpu/            the current GPU engine on the tablet (M4)
  Exp 22 QAT    ~/HDFyer-Mobile/outputs/qat/pages/qat_int8_cpu/        the shipped QAT INT8 model, laptop CPU (M5)
  Exp 23        --new (default outputs/exp23/pages/qatfin_int8_cpu/)   the new INT8 model, laptop CPU
The CPU INT8 pages come from HDFyer-Mobile's bench/int8_pages.py, a line-for-line port of the app's planner and
stitcher (byte-identical to the tablet CPU path, M5). The finish is production's (hdfyer.render.finish, through
HDFyer-Mobile's bench/npu_quality.finish), applied to GPU FP16 and Exp 22 only.

Scores (npu_quality's PSNR and LPIPS AlexNet, area-weighted tiles): Exp 23 raw vs (a) GPU FP16 + finish and vs
(b) Exp 22 QAT + finish; for context Exp 22 QAT + finish vs (a) (M5's comparison). Mean and worst page, overall and
per exam style (set A-E).

Crops: the 3 most different 256x256 spots of Exp 23 raw vs GPU FP16 + finish, on the 6 pages where Exp 23 is worst
by LPIPS vs (a). One image per spot, three labelled panels at actual size:
  Exp 22 QAT + finish | Exp 23 raw | GPU FP16 + finish
Writes <out>/compare.json, compare.md, crops/*.png, crops/index.md.

    python experiments/exp23/compare_exam.py
"""
import argparse, json, os, sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MOBILE = Path(os.environ.get("HDFYER_MOBILE", Path.home() / "HDFyer-Mobile"))
sys.path.insert(0, str(MOBILE / "bench")); sys.path.insert(0, str(MOBILE)); sys.path.insert(0, str(ROOT))
from npu_quality import finish, psnr, Lpips, worst_crops  # noqa: E402

M4 = MOBILE / "outputs/phase0b"
EXP22 = MOBILE / "outputs/qat/pages/qat_int8_cpu"


def label(img, text):
    bar = np.full((22, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", default=str(ROOT / "outputs/exp23/pages/qatfin_int8_cpu"))
    ap.add_argument("--out", default=str(ROOT / "outputs/exp23"))
    ap.add_argument("--exp22", default=str(EXP22), help="Exp 22 QAT INT8 pages (default: the shipped, freshly calibrated export)")
    a = ap.parse_args()
    out = Path(a.out); crops = out / "crops"; crops.mkdir(parents=True, exist_ok=True)
    pages = json.load(open(M4 / "pages.json"))
    lp = Lpips()
    pairs = {"exp23_raw_vs_gpu_fin": None, "exp23_raw_vs_exp22_fin": None, "exp22_fin_vs_gpu_fin": None}
    rows = []
    for p in tqdm(pages, desc="exam pages", unit="page"):
        name, w, h = p["name"], p["width"], p["height"]
        load = lambda d: np.fromfile(Path(d) / f"{name}.pre.rgb", np.uint8).reshape(h * 2, w * 2, 3)
        gpu = finish(load(M4 / "device/gpu")); e22 = finish(load(a.exp22)); e23 = load(a.new)
        row = {"name": name, "style": name.split("_", 1)[0]}
        for k, (x, ref) in {"exp23_raw_vs_gpu_fin": (e23, gpu), "exp23_raw_vs_exp22_fin": (e23, e22),
                            "exp22_fin_vs_gpu_fin": (e22, gpu)}.items():
            row[k] = {"psnr": psnr(ref, x), "lpips": lp(ref, x), "mean_abs": float(np.abs(ref.astype(np.int16) - x.astype(np.int16)).mean())}
        rows.append(row)

    def summ(rs, k):
        return {m: {"mean": float(np.mean([r[k][m] for r in rs])),
                    "worst": float(min(r[k][m] for r in rs) if m == "psnr" else max(r[k][m] for r in rs))}
                for m in ("psnr", "lpips", "mean_abs")}
    summary = {s: {k: summ([r for r in rows if s == "all" or r["style"] == s], k) for k in pairs} for s in ["all", *"ABCDE"]}

    worst_pages = [r["name"] for r in sorted(rows, key=lambda r: -r["exp23_raw_vs_gpu_fin"]["lpips"])[:6]]
    index = ["# Exp 23 crops: the key", "",
             "The 3 most different 256x256 spots of Exp 23 raw vs GPU FP16 + finish, on the 6 exam pages where Exp 23 is",
             "worst by LPIPS. Actual size. Each file has three panels, left to right:", "",
             "| panel | what |", "|---|---|",
             "| 1 | Exp 22 QAT INT8 + the CPU finish (what the app runs today on the NPU) |",
             "| 2 | Exp 23 QAT INT8, raw output (finish baked in, nothing applied after the model) |",
             "| 3 | GPU FP16 + the finish (the reference) |", "",
             "| page | spot | at (x, y) in the 2x page | mean abs diff vs GPU FP16 + finish: Exp 22 + finish / Exp 23 raw |",
             "|---|---|---|---|"]
    by_name = {p["name"]: p for p in pages}
    for name in worst_pages:
        p = by_name[name]
        load = lambda d: np.fromfile(Path(d) / f"{name}.pre.rgb", np.uint8).reshape(p["height"] * 2, p["width"] * 2, 3)
        gpu = finish(load(M4 / "device/gpu")); e22 = finish(load(a.exp22)); e23 = load(a.new)
        for s, (y0, x0, _) in enumerate(worst_crops(gpu, e23), 1):
            c = lambda img: img[y0:y0 + 256, x0:x0 + 256]
            sep = np.full((278, 6, 3), 255, np.uint8)
            panel = np.hstack([label(c(e22), "Exp 22 QAT + finish"), sep, label(c(e23), "Exp 23 raw (no finish)"), sep,
                               label(c(gpu), "GPU FP16 + finish")])
            cv2.imwrite(str(crops / f"{name}_s{s}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
            md = lambda x: float(np.abs(x.astype(np.int16) - c(gpu).astype(np.int16)).mean())
            index.append(f"| {name} | {s} | ({x0}, {y0}) | {md(c(e22)):.2f} / {md(c(e23)):.2f} |")
    (crops / "index.md").write_text("\n".join(index) + "\n")
    json.dump({"pages": rows, "summary": summary, "crop_pages": worst_pages}, open(out / "compare.json", "w"), indent=1)

    names = {"exp23_raw_vs_gpu_fin": "Exp 23 raw vs (a) GPU FP16 + finish",
             "exp23_raw_vs_exp22_fin": "Exp 23 raw vs (b) Exp 22 QAT + finish",
             "exp22_fin_vs_gpu_fin": "context: Exp 22 QAT + finish vs (a) GPU FP16 + finish"}
    L = ["| comparison (20 exam pages) | PSNR mean (worst) | LPIPS mean (worst) | mean abs diff |", "|---|---|---|---|"]
    for k, t in names.items():
        s = summary["all"][k]
        L.append(f"| {t} | {s['psnr']['mean']:.2f} ({s['psnr']['worst']:.2f}) | {s['lpips']['mean']:.4f} ({s['lpips']['worst']:.4f}) | {s['mean_abs']['mean']:.3f} |")
    L += ["", "| style | " + " | ".join(f"{t.split(' vs ')[0].replace('context: ', '')} vs {t.split(' vs ')[1]}: PSNR / LPIPS" for t in names.values()) + " |",
          "|---|---|---|---|"]
    for style in "ABCDE":
        L.append(f"| {style} | " + " | ".join(f"{summary[style][k]['psnr']['mean']:.2f} / {summary[style][k]['lpips']['mean']:.4f}" for k in names) + " |")
    L += ["", "| page | Exp 23 raw vs (a): PSNR / LPIPS | Exp 23 raw vs (b): PSNR / LPIPS | Exp 22 + finish vs (a): PSNR / LPIPS |", "|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['name']} | " + " | ".join(f"{r[k]['psnr']:.2f} / {r[k]['lpips']:.4f}" for k in names) + " |")
    (out / "compare.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:5]))


if __name__ == "__main__":
    main()
