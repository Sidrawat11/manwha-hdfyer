# SPDX-License-Identifier: Apache-2.0
"""The README's demo figures: the same crop side by side, labelled. WebP, no metadata (Pillow writes none unless given).

Real comparisons: input as published (nearest-neighbour 2x, so its pixels show) | bicubic 2x | desktop HDFyer 2x.
Experiment: reference | 2x-downscaled input (nearest-neighbour 2x) | bicubic 2x | desktop HDFyer 2x.

    python demo/tools/make_figures.py --up <upscale_desktop.py output> --reference <space_reference.png> --out demo/figures
"""
import argparse, re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
# id, crop in input pixels (x, y, w, h), output name: the same crops as the model repository's figures
REAL = [("05_zen-of-python", (520, 335, 170, 110), "comic_zen_of_python_desktop"),
        ("18_oga-mascot-run", (470, 220, 200, 150), "illustration_mascot_run_desktop")]
SPACE = ("space_input", (300, 300, 180, 140), "experiment_space_lineart")


def panel_row(panels, labels):
    pw, ph = panels[0].size
    gap, bar = 6, 34
    out = Image.new("RGB", (len(panels) * pw + (len(panels) - 1) * gap, ph + bar), (16, 20, 24))
    d, f = ImageDraw.Draw(out), ImageFont.truetype(FONT, 17)
    for k, (im, lab) in enumerate(zip(panels, labels)):
        x0 = k * (pw + gap)
        out.paste(im, (x0, bar)); d.text((x0 + 8, 8), lab, font=f, fill=(255, 255, 255))
    return out


EMAILISH = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def save(im, p):
    """Under ~300 KB, and (since the repository's scrub check reads binaries too) no byte run that looks like an
    e-mail address by chance: the quality steps down until both hold."""
    q = 90
    while True:
        im.save(p, "WEBP", quality=q, method=6)
        if (p.stat().st_size < 300_000 and not EMAILISH.search(p.read_bytes())) or q <= 60:
            return q
        q -= 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--up", required=True); ap.add_argument("--reference", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    up, out = Path(a.up), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for i, (x, y, w, h), name in REAL + [SPACE]:
        box2 = (2 * x, 2 * y, 2 * (x + w), 2 * (y + h))
        inp = Image.open(up / f"{i}.input.png").convert("RGB").crop((x, y, x + w, y + h)).resize((2 * w, 2 * h), Image.NEAREST)
        bic = Image.open(up / f"{i}.bicubic.png").convert("RGB").crop(box2)
        hd = Image.open(up / f"{i}.hdfyer.png").convert("RGB").crop(box2)
        if i == SPACE[0]:
            ref = Image.open(a.reference).convert("RGB").crop(box2)
            im = panel_row([ref, inp, bic, hd], ["Reference", "Input (2x down)", "Bicubic 2x", "Desktop HDFyer 2x"])
        else:
            im = panel_row([inp, bic, hd], ["Input (as published)", "Bicubic 2x", "Desktop HDFyer 2x"])
        p = out / f"{name}.webp"
        q = save(im, p)
        print(p.name, im.size, p.stat().st_size, "q", q)


if __name__ == "__main__":
    main()
