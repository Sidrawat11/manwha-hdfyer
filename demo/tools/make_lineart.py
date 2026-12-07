# SPDX-License-Identifier: Apache-2.0
"""Turn a photo into black-on-white line art, deterministically, with OpenCV only (the demo's experiment input).

Method: XDoG, the extended difference of Gaussians (Winnemöller et al., 2012), in its tau form:
    E = G(sigma) - tau * G(k * sigma)          on the grey image scaled to [0, 1]
    out = 1                    where E > eps
          1 + tanh(phi * E)    elsewhere    (dark lines on the darker side of edges)
A flat area of any brightness gives E = (1 - tau) * value >= 0, so it stays white; edges become dark lines.
The photo is first resized to WIDTH px wide (INTER_AREA). The parameters below were chosen once, before anything was
upscaled, and are not tuned per result.

    python demo/tools/make_lineart.py <photo> <out.png>
"""
import sys

import cv2
import numpy as np

WIDTH = 1600          # reference width, px
SIGMA = 1.2           # inner Gaussian, px
K = 1.6               # outer Gaussian = K * SIGMA
TAU = 0.985           # weight of the outer Gaussian
EPS = 0.0             # threshold on E
PHI = 100.0           # steepness of the soft threshold


def lineart(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    img = cv2.resize(bgr, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    g1 = cv2.GaussianBlur(grey, (0, 0), SIGMA)
    g2 = cv2.GaussianBlur(grey, (0, 0), SIGMA * K)
    e = g1 - TAU * g2
    out = np.where(e > EPS, 1.0, 1.0 + np.tanh(PHI * e))
    return np.clip(np.rint(out * 255), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    art = lineart(cv2.imread(src, cv2.IMREAD_COLOR))
    cv2.imwrite(dst, cv2.cvtColor(art, cv2.COLOR_GRAY2BGR))
    print(dst, art.shape[1], "x", art.shape[0])
