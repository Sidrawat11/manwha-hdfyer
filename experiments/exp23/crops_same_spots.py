"""Exp 23 export fix: the crops at the SAME spots as the first comparison (outputs/exp23/crops/index.md), so the
blotchy grain on set D can be checked where it was seen. Four labelled panels per spot, actual size:
  Exp 22 QAT + finish | Exp 23 raw, fresh calibration | Exp 23 raw, QAT ranges | GPU FP16 + finish
Writes outputs/exp23/fixed/crops_same_spots/<page>_s<k>.png and index.md (mean abs diff vs GPU FP16 + finish, and the
mean abs difference between neighbouring pixels in the crop's dark area, a grain measure).

    python experiments/exp23/crops_same_spots.py
"""
import json, os, re, sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
MOBILE = Path(os.environ.get("HDFYER_MOBILE", Path.home() / "HDFyer-Mobile"))
sys.path.insert(0, str(MOBILE / "bench")); sys.path.insert(0, str(MOBILE)); sys.path.insert(0, str(ROOT))
from npu_quality import finish  # noqa: E402

M4 = MOBILE / "outputs/phase0b"
SRC = {"Exp 22 QAT + finish": (MOBILE / "outputs/qat/pages/qat_int8_cpu", True),
       "Exp 23 raw, fresh calib": (ROOT / "outputs/exp23/pages/qatfin_int8_cpu", False),
       "Exp 23 raw, QAT ranges": (ROOT / "outputs/exp23/pages/qatfin_qr_int8_cpu", False),
       "GPU FP16 + finish": (M4 / "device/gpu", True)}


def label(img, text):
    bar = np.full((22, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def grain(c):
    """Mean abs difference between horizontal neighbours, in levels, over the crop's dark pixels (luma < 60)."""
    y = c.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    d = np.abs(np.diff(y, axis=1)); dark = (y[:, 1:] < 60) & (y[:, :-1] < 60)
    return float(d[dark].mean()) if dark.any() else float("nan")


def main():
    spots = re.findall(r"^\| (\w+) \| (\d) \| \((\d+), (\d+)\) \|", (ROOT / "outputs/exp23/crops/index.md").read_text(), re.M)
    pages = {p["name"]: p for p in json.load(open(M4 / "pages.json"))}
    out = ROOT / "outputs/exp23/fixed/crops_same_spots"; out.mkdir(parents=True, exist_ok=True)
    L = ["# Exp 23 export fix: crops at the first comparison's spots", "",
         "Panels, left to right: " + " | ".join(SRC), "",
         "| page | spot | mean abs diff vs GPU FP16 + finish: " + " / ".join(list(SRC)[:3]) +
         " | dark-area grain (levels): " + " / ".join(SRC) + " |", "|---|---|---|---|"]
    cache = {}
    for name, s, x0, y0 in spots:
        x0, y0 = int(x0), int(y0)
        if name not in cache:
            p = pages[name]; shape = (p["height"] * 2, p["width"] * 2, 3)
            cache = {name: {k: (finish if fin else (lambda a: a))(np.fromfile(d / f"{name}.pre.rgb", np.uint8).reshape(shape))
                             for k, (d, fin) in SRC.items()}}
        crops = {k: v[y0:y0 + 256, x0:x0 + 256] for k, v in cache[name].items()}
        sep = np.full((278, 6, 3), 255, np.uint8)
        panels = []
        for k, c in crops.items():
            panels += [label(c, k), sep]
        cv2.imwrite(str(out / f"{name}_s{s}.png"), cv2.cvtColor(np.hstack(panels[:-1]), cv2.COLOR_RGB2BGR))
        g = crops["GPU FP16 + finish"].astype(np.int16)
        md = [f"{np.abs(crops[k].astype(np.int16) - g).mean():.2f}" for k in list(SRC)[:3]]
        gr = [f"{grain(crops[k]):.2f}" for k in SRC]
        L.append(f"| {name} | {s} | {' / '.join(md)} | {' / '.join(gr)} |")
    (out / "index.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
