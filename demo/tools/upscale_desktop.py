# SPDX-License-Identifier: Apache-2.0
"""Upscale a few images 2x two ways: bicubic (OpenCV INTER_CUBIC) and the desktop pipeline exactly as shipped.

The images are packed into one temporary CBZ (pages in name order), and hdfyer.pipeline.process_all runs on it as
main.py would: the distilled student (models/hdfyer/hdfyer-2x-s-r2.pth), TensorRT FP16 if installed, 512-row strips,
then the CPU finish (edge-masked sharpen, near-black cleanup) and JPEG at quality 92 inside the output CBZ. Pages are
decoded with OpenCV (IMREAD_COLOR) for both methods, as the pipeline's reader does.

    python demo/tools/upscale_desktop.py --out <dir> <image> ...      (run from the repository root)

Writes <dir>/<stem>.input.png, <stem>.bicubic.png, <stem>.hdfyer.png (the pipeline's JPEG, decoded) and
<dir>/upscale.json (backend in use, model file and hash, sizes).
"""
import argparse, hashlib, io, json, shutil, sys, zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    work = out / "_pipeline"
    shutil.rmtree(work, ignore_errors=True)
    (work / "library").mkdir(parents=True)
    stems = [Path(p).stem for p in a.images]
    with zipfile.ZipFile(work / "library" / "demo.cbz", "w") as z:
        for i, p in enumerate(a.images):
            z.write(p, f"{i:03d}{Path(p).suffix.lower()}")
    info = {"images": {}}
    for p, s in zip(a.images, stems):
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        cv2.imwrite(str(out / f"{s}.input.png"), img)
        cv2.imwrite(str(out / f"{s}.bicubic.png"), cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC))
        info["images"][s] = {"width": w, "height": h, "source_file": Path(p).name}

    from hdfyer import pipeline
    from hdfyer.digest import trt as trt_backend
    weights = pipeline.WEIGHTS
    pipeline.process_all(work / "library", work / "out", weights, backend="auto")
    with zipfile.ZipFile(work / "out" / "demo.cbz") as z:
        names = sorted(n for n in z.namelist() if not n.endswith("/"))
        assert len(names) == len(stems), names
        for n, s in zip(names, stems):
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(str(out / f"{s}.hdfyer.png"), img)
            info["images"][s]["pipeline_page"] = n
    info.update(model=str(weights), model_sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
                tensorrt_available=trt_backend.is_available(),
                backend_in_use="trt (TensorRT FP16)" if trt_backend.is_available() else "eager (PyTorch)",
                bicubic="OpenCV INTER_CUBIC", output="JPEG quality 92 in the output CBZ (pipeline default), decoded to PNG here")
    (out / "upscale.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "images"}, indent=1))


if __name__ == "__main__":
    main()
