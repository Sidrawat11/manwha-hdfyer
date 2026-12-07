# ManwhaHDFyer

ManwhaHDFyer is the desktop side of HDFyer: a pipeline that takes comic and webtoon chapters stored as CBZ comic
archives and writes sharper 2× versions of them, on an NVIDIA GPU, chapter by chapter. It is also where HDFyer's model
was made. HDFyer is a small 2× upscaler distilled from a much larger one, and this repository holds the code that
trained it.

> **The on-device / NPU version lives in [Sidrawat11/hdfyer](https://github.com/Sidrawat11/hdfyer).** That repository
> has the Android engine library, a demo app, the benchmark app, the export, quantisation and QAT scripts, the model
> card and the measured results. Start there if you want HDFyer on a phone or tablet.

## Licensing

- **Code**: Apache-2.0 (`LICENSE`). Releases published before the switch to Apache-2.0 were MIT and stay MIT.
- **Model weights**: CC BY-NC-SA 4.0, non-commercial. The weights are not in this repository; see the
  [model card](models/hdfyer/README.md).
- **Demo images**: each under its own licence, listed in `demo/ATTRIBUTION.md`.

---

## The model

HDFyer is a SPAN-S network, a lightweight super-resolution architecture.

- **Size**: 410,700 parameters once its re-parameterised layers are folded. The INT8 file compiled for the MediaTek
  MT6989 is 559 KB.
- **How it was made**: it started from the public IllustrationJaNai V3 SPAN-S weights and was then distilled toward
  4x-UltraSharp. Distilling means training a small model to copy a much larger one: here, 4x-UltraSharp's output,
  halved to 2×. For the NPU it was then fine-tuned with quantisation-aware training (QAT), so the 8-bit integer
  version learns to live with its own rounding.
- **Training data**: a few hundred comic and webtoon pages. Evaluation used 150 pages from series that were never
  used in training.

## Results

All numbers are for the on-device model. They come from the model repository's measurements, where each one is traced
to its source file.

| | |
|---|---|
| Speed | 79 ms per 384 × 800 strip on the tablet's NPU (median of 300 runs): 2.5× faster than the GPU in FP16 and about 12× faster than the CPU in INT8. All 74 operations run on the NPU, in one partition. |
| Heat | No throttling over 30 minutes on the NPU. The GPU throttles within 2 minutes. |
| Energy | 0.66 J per page on the NPU, on a benchmark of 150 test pages averaging 3.6 strips each. That is about 6–8× less than the GPU (3.9–5.5 J per page; two measurement methods disagree, hence the range) and about 15× less than the CPU (about 10 J). |
| Quality | The QAT INT8 model shows no measurable quality loss against FP32 on the evaluation protocol. |
| Tall pages | An 800 × 16,000-px page completes in about 2 s on the NPU (engine level, generated page). |

**The trade-off, honestly.** The shipped model's sharper finish was chosen by eye. On closeness metrics, LPIPS
included, the earlier unsharpened model scores higher. On soft painted art HDFyer is roughly level with bicubic
upscaling; on grainy, textured art bicubic scores better.

## Demo

The same two openly licensed images as the model repository's demo, upscaled 2x here by the desktop pipeline as it
ships: the distilled student (`hdfyer-2x-s-r2`) in TensorRT FP16, then the CPU finish and JPEG at quality 92. Both
images were published at low resolution and have no high-resolution original, so they are compared with bicubic
visually and with no-reference metrics.

![Zen of Python comic crop: input, bicubic, desktop HDFyer](demo/figures/comic_zen_of_python_desktop.webp)
"The Zen of Python illustrated" (17-panel strip) by Karlisson M. Bezerra (Hacktoon), licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/), via Wikimedia Commons
(https://commons.wikimedia.org/wiki/File:The_Zen_of_Python_illustrated.png). Image published at low resolution,
upscaled 2x.

![Mascot Run sprite sheet crop: input, bicubic, desktop HDFyer](demo/figures/illustration_mascot_run_desktop.webp)
"Crocodile Mascot Run (sprite-sheet promo art)" by bevouliin.com, CC0 1.0 (public domain dedication), via OpenGameArt
(https://opengameart.org/content/bevouliin-free-game-sprites-crocodile-mascot-running-and-jumping-boy-game-character).
Image published at low resolution, upscaled 2x.

No-reference estimates (MUSIQ: higher is better; NIQE: lower is better; pyiqa 0.1.17). They estimate how natural an
image looks, not whether its detail is right:

| Image | MUSIQ bicubic | MUSIQ desktop HDFyer | NIQE bicubic | NIQE desktop HDFyer |
|---|---|---|---|---|
| Zen of Python (700 × 2400) | **37.4** | 24.5 | 11.0 | **10.1** |
| Mascot Run (800 × 800) | 56.0 | **70.4** | **9.9** | 12.4 |

Each metric picks bicubic once. By eye, HDFyer's lettering and outlines are the crisper ones in both figures.

### Experiment

![Line-art experiment crop: reference, 2x-downscaled input, bicubic, desktop HDFyer](demo/figures/experiment_space_lineart.webp)
Experiment: a public-domain NASA image (NASA, Apollo 17 crew: "View of the Earth seen by the Apollo 17 crew traveling
toward the moon", AS17-148-22727) converted to line art with XDoG, the extended difference of Gaussians (script:
`demo/tools/make_lineart.py`), downscaled 2x, then upscaled. Openly licensed comic art that permits AI processing is
scarce, so this tests line work on an input that can be shared freely. It is a synthetic input, not a real comic page.
The line-art reference, the downscaled input and both outputs are dedicated to the public domain (CC0 1.0); the
original photograph: NASA.

This input has a full-resolution reference (the 1,600-px line art), so it gets the full protocol: shrunk 2x by area
averaging, upscaled back, and compared with the reference (PSNR on RGB, SSIM on grey, LPIPS with AlexNet: lower is
better).

| Method | PSNR (dB) | SSIM | LPIPS ↓ |
|---|---|---|---|
| Bicubic | 21.31 | 0.951 | 0.083 |
| Desktop HDFyer | **22.49** | **0.963** | **0.046** |

What it looks like: HDFyer's strokes are solid black on clean white, like the reference, where bicubic's are grey and
soft. The fine texture is redrawn rather than recovered, though: many small strokes come out fused or reshaped into
blobs that differ from the reference's, and the smallest specks disappear. The photograph has no stars, so star
handling was not tested.

---

## How the desktop pipeline works

```
CBZ → decode pages
    → cut each page into fixed 512-row strips
    → group same-shape strips into batches → HDFyer 2× on the GPU (TensorRT, FP16)
    → stitch each page back together, blending the overlaps
    → (background threads) sharpen → clean up near-black → JPEG
    → output CBZ, written as .part and renamed when the chapter is complete
```

**Strip planner** (`hdfyer/digest/strips.py`). A webtoon page is usually much taller than it is wide, too big to
upscale in one go. Every page is cut into strips of exactly 512 rows that step down the page with 32 rows of overlap,
so each seam has context on both sides. The last strip is anchored to the bottom of the page, and pages shorter than
one strip are padded.

**HDFyer** (`hdfyer/digest/model.py`, [model card](models/hdfyer/README.md)). The model's re-parameterised
convolutions are folded once at load time, which leaves the 410,700-parameter network that runs.

**TensorRT engines** (`hdfyer/digest/trt.py`). TensorRT is NVIDIA's runtime that compiles a model into an "engine"
tuned for one GPU and one input shape. Engines use FP16 (half-precision numbers, faster on modern GPUs). They are built
once per page width and cached.

**Batch size from the profiler** (`hdfyer/digest/batch_profile.py`). Several strips can go through the model in one
pass (a batch). The first time the program sees a page width on a GPU, it times a few batch sizes, stops before a batch
would use too much of the GPU's memory, and stores the best one in `cache/<gpu>.json`.

**CPU overlap** (`hdfyer/render/finish.py`). Once a page is stitched, it is sharpened with an edge-masked unsharp mask
(only edges are sharpened, so flat colour, gradients and grain are left alone), near-black pixels are set to pure
black, and the page is encoded as JPEG. All of this happens on background threads while the GPU works on the next
strips.

**Loud fallbacks** (`hdfyer/digest/engine.py`). If an engine cannot be built or fails while running, that strip shape
falls back to plain PyTorch for the rest of the run. If the GPU runs out of memory, the program frees the failed engine
and retries with a smaller batch. Every fallback is printed.

### Code layout

The pipeline has three parts: **ingest** (find and read chapters), **digest** (strips through the model and back into
pages) and **render** (finish and write the output).

```
main.py                          command line: parses the flags, calls hdfyer.pipeline.process_all
hdfyer/pipeline.py               one chapter at a time: load the model, then ingest -> digest -> render per chapter
hdfyer/parallel.py               --parallel N: warm-up, worker processes, per-process thread limits
hdfyer/ingest/library.py         which chapters in data/library/ still need doing
hdfyer/ingest/reader.py          CBZ -> decoded pages, and decoding the next chapter ahead
hdfyer/digest/strips.py          pages -> fixed 512-row strips (anchored last strip, padded short pages)
hdfyer/digest/batches.py         groups same-shape strips into batches
hdfyer/digest/model.py           loads HDFyer and folds its convolutions once
hdfyer/digest/engine.py          upload, forward pass, download; backend choice, fallbacks, out-of-memory recovery
hdfyer/digest/trt.py             TensorRT engine build, cache and run
hdfyer/digest/batch_profile.py   best batch size per GPU and page width, kept in cache/<gpu>.json
hdfyer/digest/stitch.py          collects each page's strips and blends them back into a page
hdfyer/render/finish.py          sharpening, black cleanup and JPEG encoding on background threads
hdfyer/render/package.py         writes the output CBZ (reproducible: fixed timestamps)
tests/                           tests that need no GPU or model, one file per part; python -m tests.run_all
experiments/                     the numbered experiments behind every change (see experiments/README.md), code only
```

### Repository layout

```
data/                    inputs, gitignored
  library/               your CBZ comic archives, kept as they are
  training/v3/           the training set, rebuilt from the library by its recipe.json
  exams/A..E/            the evaluation sets and their manifests
  teacher/               the teacher model's 2x targets for the training and evaluation sets
outputs/<expNN-name>/    everything generated (each run folder has a manifest.json), gitignored
models/  cache/          weights (not committed); GPU profiles and TensorRT engines
hdfyer/  main.py  tests/ the program and its tests
experiments/  assets/
```

`python experiments/data/rebuild_datasets.py build` rebuilds `data/training/` and `data/exams/` from `data/library/`,
and `verify` checks them against their recipe and manifests.

---

## Requirements

- Python 3.10+ (developed on 3.12).
- An NVIDIA GPU with CUDA. Developed on an 8 GB laptop GPU.
- Optional, recommended: TensorRT (`tensorrt-cu12`) and `onnx`, for the fast path.

## Setup

```bash
git clone https://github.com/Sidrawat11/manwha-hdfyer.git
cd manwha-hdfyer
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

Install PyTorch with CUDA first. pip's default index ships CPU-only builds, so use the PyTorch CUDA index (pick your
CUDA version on [pytorch.org](https://pytorch.org/get-started/locally/)):

```bash
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install tensorrt-cu12==11.4.0.106 onnx==1.23.2   # optional, recommended
```

Put the HDFyer weights at `models/hdfyer/hdfyer-2x-s-r2.pth`. They are not in the repository; see the
[model card](models/hdfyer/README.md).

The experiments that run 4x-UltraSharp also need `models/4x-UltraSharp.pth`, from its author's
[official page](https://huggingface.co/Kim2091/UltraSharp) (CC BY-NC-SA 4.0; linked, not included here).

## Usage

Put your CBZ comic archives in `data/library/` (any folder structure; every `*.cbz` is found), then:

```bash
python main.py
```

Output goes to `outputs/upscaled/`, mirroring the input folders. Chapters already done are skipped, so an interrupted
run picks up where it stopped.

| Flag | Default | What it does |
|---|---|---|
| `--backend auto\|trt\|compiled\|eager` | `auto` | Inference runtime. `auto` is TensorRT if installed, else plain PyTorch (`eager`). |
| `--weights PATH` | `models/hdfyer/hdfyer-2x-s-r2.pth` | HDFyer weights. |
| `--batch auto\|N` | `auto` | Strips per forward pass. `auto` uses the profiled best batch for this GPU and page width; a number overrides it. |
| `--cpu-workers N` | `min(4, CPU count)` | Background threads for sharpening and JPEG encoding. |
| `--max-inflight N` | `3` | Most finished pages waiting for those threads at once. |
| `--no-overlap` | off | Do the sharpening and encoding on the main thread, for debugging and comparison. |
| `--parallel N` | `1` | Chapters processed at once, each in its own worker process with its own copy of the model. For large GPUs, where one Python process can't keep the GPU busy. |

Run the tests (no GPU or model needed):

```bash
python -m tests.run_all
```

---

## Known limitations

- **HDFyer smooths film grain and paper texture.** It was trained to minimise the average pixel difference from its
  target, which rewards a safe average where the target has fine random grain.
- **The first time a page width is seen costs an engine build** plus a short batch profile. Both are cached, so it
  happens once per width per GPU.
- **NVIDIA GPU required.** There is no CPU mode here. Without TensorRT the same model runs in plain PyTorch, more
  slowly.
- **Paths are hard-coded** in `main.py` (`data/library/` in, `outputs/upscaled/` out).

## Project history

- **Phase 0, MVP.** A short script around Real-ESRGAN, with a stitching bug that doubled panels.
- **Phase 1, modular rewrite.** Streaming CBZ-to-CBZ processing with no temporary files, blended seams, FP16,
  sharpening and resume support.
- **Phase 2, custom engine.** Real-ESRGAN replaced by our own inference code, a GPU memory profiler and batching.
- **Phase 3, speed.** A series of measured experiments ([experiments/](experiments/)): smarter strips, TensorRT, CPU
  overlap. Then HDFyer, distilled from 4x-UltraSharp, became the only model the pipeline runs.
- **Phase 4, on-device.** HDFyer quantised for the MediaTek NPU: see
  [Sidrawat11/hdfyer](https://github.com/Sidrawat11/hdfyer).

## Roadmap

- [ ] A training objective that keeps film grain and paper texture
- [ ] Command-line paths and output format/quality
- [ ] Skip credit pages
- [ ] Desktop comparer with a slider and synced zoom

## Credits

- **4x-UltraSharp** by Kim2091 ([official page](https://huggingface.co/Kim2091/UltraSharp)), CC BY-NC-SA 4.0: the
  teacher HDFyer was distilled toward.
- **IllustrationJaNai V3** (2x SPAN-S) by the-database
  ([official release](https://github.com/the-database/MangaJaNai/releases/tag/3.0.0)), CC BY-NC 4.0: HDFyer's
  starting weights.

## License

Code: Apache-2.0, see [LICENSE](LICENSE). Earlier releases published under MIT remain available under MIT. Model
weights: CC BY-NC-SA 4.0 (see the model card).
