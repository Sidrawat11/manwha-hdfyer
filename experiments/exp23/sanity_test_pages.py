"""Exp 23 export fix, the sanity check before any scoring: the EXPORTED INT8 model on the 30 test pages must score what
the training's fake-quant model scored (scores.json: 41.36 dB vs r2 FP16 + finish at the best checkpoint), within
about 0.3 dB. If not, the activation-range mapping is wrong.

Runs HDFyer-Mobile's bench/int8_pages.upscale (the app's planner and stitcher, CPU LiteRT) on outputs/exp23/bank/test
<NN>_lr.png, compares with <NN>_ref.png (r2 FP16 + finish), for each --name given (INT8 models at 384 x 720/800/876).

    python experiments/exp23/sanity_test_pages.py hdfyer-2x-s-qatfin-qr hdfyer-2x-s-qatfin
"""
import glob, json, os, sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
MOBILE = Path(os.environ.get("HDFYER_MOBILE", Path.home() / "HDFyer-Mobile"))
sys.path.insert(0, str(MOBILE / "bench"))
import int8_pages as P  # noqa: E402


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def main():
    names = sys.argv[1:]
    test = sorted(glob.glob(str(ROOT / "outputs/exp23/bank/test/*_lr.png")))
    fq = json.load(open(ROOT / "outputs/exp23/cloud/scores.json"))["best"]
    out = {"fake_quant_best": {"ckpt": fq["ckpt"], "psnr_vs_r2_finished": fq["psnr_vs_r2_finished"]}, "pages": len(test)}
    for name in names:
        models = {w: P.Model(MOBILE / f"outputs/models/{name}_384x{w}_v2raw_int8.tflite") for w in P.WIDTHS}
        scores = []
        for p in tqdm(test, desc=name, unit="page"):
            lr = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            ref = cv2.cvtColor(cv2.imread(p.replace("_lr.png", "_ref.png")), cv2.COLOR_BGR2RGB)
            scores.append(psnr(P.upscale(models, lr), ref))
        out[name] = {"psnr_vs_r2_finished": float(np.mean(scores)), "worst": float(min(scores)),
                     "gap_to_fake_quant_db": float(np.mean(scores) - fq["psnr_vs_r2_finished"])}
        print(f"{name}: {np.mean(scores):.2f} dB vs r2 FP16 + finish (worst {min(scores):.2f}); fake-quant "
              f"{fq['psnr_vs_r2_finished']:.2f}; gap {np.mean(scores) - fq['psnr_vs_r2_finished']:+.2f} dB", flush=True)
    json.dump(out, open(ROOT / "outputs/exp23/sanity_test_pages.json", "w"), indent=1)


if __name__ == "__main__":
    main()
