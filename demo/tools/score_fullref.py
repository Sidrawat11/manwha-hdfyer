# SPDX-License-Identifier: Apache-2.0
"""Full-reference scores of 2x outputs against a reference, with the same settings as the model repository's
benchmark: PSNR on RGB (8-bit, whole image); SSIM on grey (11 x 11 Gaussian, sigma 1.5, standard constants, mean over
the image); LPIPS (AlexNet, lpips 0.1.4, inputs in [-1, 1], in 1024-row bands averaged by area).

    python demo/tools/score_fullref.py <reference.png> <method>=<output.png> ...
"""
import json, sys

import cv2
import numpy as np


def ssim(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64); b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, cov = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    return float((((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2))).mean())


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def lpips_banded(net, to_t, hr, out):
    import torch
    tot, area = 0.0, 0
    H = hr.shape[0]
    cuts = list(range(0, H, 1024)) + [H]
    if len(cuts) > 2 and cuts[-1] - cuts[-2] < 256:      # a short remainder joins the band above
        cuts.pop(-2)
    with torch.no_grad():
        for y, y1 in zip(cuts[:-1], cuts[1:]):
            a, b = hr[y:y1], out[y:y1]
            tot += float(net(to_t(a), to_t(b)).mean()) * a.shape[0]; area += a.shape[0]
    return tot / area


def main():
    import torch, lpips
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    to_t = lambda x: torch.from_numpy(cv2.cvtColor(x, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()).float().div(127.5).sub(1)[None].to(dev)
    hr = cv2.imread(sys.argv[1], cv2.IMREAD_COLOR)
    rows = {}
    for arg in sys.argv[2:]:
        m, p = arg.split("=", 1)
        out = cv2.imread(p, cv2.IMREAD_COLOR)
        assert out.shape == hr.shape, (m, out.shape, hr.shape)
        rows[m] = {"psnr_db": round(psnr(hr, out), 4), "ssim": round(ssim(hr, out), 5),
                   "lpips": round(lpips_banded(net, to_t, hr, out), 5)}
    print(json.dumps({"device": dev, "lpips_version": lpips.__version__ if hasattr(lpips, "__version__") else "0.1.4",
                      "scores": rows}, indent=1))


if __name__ == "__main__":
    main()
