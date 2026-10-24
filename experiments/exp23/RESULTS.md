# Exp 23: QAT with the finish baked in. Overnight run, 2026-10-24

**Verdict: not yet.** As exported today, Exp 23's INT8 model can't replace Exp 22 QAT + the CPU finish. Its raw
output scores 39.36 dB / LPIPS 0.0314 against GPU FP16 + finish. Exp 22 + finish scores 40.51 / 0.0244.

**But the training worked.** The same weights at FP32 score 41.02 dB / **LPIPS 0.0071**, better than today's pipeline
on both measures. The loss happens in the INT8 conversion. HDFyer-Mobile's export calibrates fresh min/max activation
ranges (post-training); it doesn't use the ranges the QAT trained against, and those were still Exp 22's.
The next fix belongs in the export, not the training (see the end).

## What ran

- **Cloud:** `experiments/exp23/qat_job.py --auto --gpus RTX_5090 --max-usd 3 --max-hours 4 --train-minutes 45 --deadline 09:00`.
  Launched detached at 05:24, done at 06:28.
  - **$0.73 in total.** Three hosts were dropped early, each for a different reason: 127613 (AU) uploaded at 46 Mbit/s,
    138986 was still loading after 6 min, 41987 uploaded at 10 Mbit/s. Together they cost $0.14. The fourth,
    149895 (Indiana, US), did the work: 51 min, $0.59.
  - **`vastai show instances` afterwards: 0 instances.**
  - A first launch attempt failed before renting anything: `vastai` wasn't on PATH. It was relaunched with the venv's
    bin/ on PATH. The log is `cloud_run.failed-launch.log`.
- **Training:** 39,242 steps in 45 min (15 steps/s) from Exp 22's `qat_best.pt`.
- **Fake-quant score** (30 test pages, raw output, no finish, against r2 FP16 + finish): 35.73 dB at step 0, 41.36 dB
  at the best checkpoint (step 29,772; worst page 37.45). Against the finished teacher: 32.99 → 34.83 dB.
- **Export** (`export_check.sh … hdfyer-2x-s-qatfin`): **74/74 ops, 1 partition, on all 3 shapes.**

## The watch item: INT8 against its own FP32 (the quantiser's 5 exam crops, the same crops for every export)

| model | 384x720 | 384x800 | 384x876 |
|---|---|---|---|
| Exp 22 QAT (shipped) | 38.92 dB | 39.25 dB | 38.02 dB |
| Exp 23 smoke (50 steps) | 36.63 | 36.65 | 36.72 |
| **Exp 23 cloud** | **34.65** | **34.40** | **34.55** |

The gap grew with training: about 4 dB worse than Exp 22. This is where the quality goes.

## The 20 exam pages (M4/M5's pages, CPU INT8, byte-identical to the tablet's CPU path)

Exp 23 raw = the new model's output with nothing applied after it.

| comparison | PSNR mean (worst) | LPIPS mean (worst) |
|---|---|---|
| **Exp 23 raw INT8** vs (a) GPU FP16 + finish | 39.36 (36.86) | 0.0314 (0.1051) |
| **Exp 23 raw INT8** vs (b) Exp 22 QAT + finish | 38.02 (35.86) | 0.0191 (0.0558) |
| today: Exp 22 QAT + finish vs (a) | 40.51 (37.48) | 0.0244 (0.0678) |
| diagnostic: Exp 23 raw **FP32** vs (a) | 41.02 (37.22) | **0.0071** (0.0141) |
| diagnostic: Exp 23 raw FP32 vs (b) | 39.88 (37.13) | 0.0291 (0.0855) |

Per style, against (a) GPU FP16 + finish, PSNR / LPIPS:

| style | Exp 23 raw INT8 | Exp 22 QAT + finish |
|---|---|---|
| A | 38.74 / 0.0168 | 40.93 / 0.0135 |
| B | 40.97 / 0.0138 | 41.24 / 0.0110 |
| C | 40.69 / 0.0192 | 41.15 / 0.0174 |
| D | 38.48 / **0.0789** | 40.40 / 0.0544 |
| E | 37.94 / 0.0285 | 38.83 / 0.0255 |

Every style is worse than today. D (the gritty overlay) is worst, and A loses 2.2 dB. Per-page numbers are in
`compare.md`, the FP32 diagnostic in `fp32_diagnostic/`.

## Crops (`crops/`, key in `crops/index.md`)

There are 18 crops: 3 spots on each of the 6 pages where Exp 23 is worst. Each has three labelled panels: Exp 22 QAT +
finish | Exp 23 raw | GPU FP16 + finish. Five of the six pages are set D. In their dark textured areas, Exp 23 raw
shows blotchy grain that neither reference has (e.g. `D_007_s1.png`). That is coarse INT8 steps in near-black tones,
which the CPU finish's near-black cleanup used to flatten.

## What the finish costs today, i.e. what dropping it would save

| where | per page | share |
|---|---|---|
| tablet (Kotlin, 4 threads) | 547 ms median, 1.2 s worst | 25% of page time on the GPU path; more on the NPU path |
| desktop (1 thread, production) | 255 ms | overlapped with the GPU on 4 workers |

## Next (not done)

Make the export use the QAT ranges. Either export the INT8 model with the activation ranges stored in `qat_best.pt`
(`act_ranges`) instead of the quantiser's fresh min/max calibration, or recalibrate the ranges during training so
the two agree (`--recalibrate` at start, plus periodic recalibration). Then rerun `export_check.sh` and
`compare_exam.py`. The FP32 result (LPIPS 0.0071) is the ceiling this could reach.

---

# Fixed export (2026-10-24): INT8 with the activation ranges the QAT trained with

**Verdict: yes against what ships today. A tie against Exp 22 re-exported the same way.**
- **Against today's shipped model:** Exp 23's raw INT8 output (no finish) beats Exp 22 QAT + the CPU finish on both
  PSNR and LPIPS against GPU FP16 + finish, in every style. The blotchy dark-area grain on set D is gone.
- **Against Exp 22 re-exported the same way (the fair comparison):** Exp 22 improves too, and then Exp 23 ties on
  PSNR (−0.03 dB) and is better on LPIPS. So the strict bar, better on both measures, is met only against the shipped
  export.
- Either way, Exp 23 delivers the finished look with no CPU finish (547 ms per page on the tablet).
- **Not yet measured on the NPU itself**, only on the CPU INT8 path, which is byte-identical to the tablet's CPU. That
  is the next step, on the tablet.

## What changed

- `~/HDFyer-Mobile/export/qat_ranges.py`: the checkpoint's 72 fake-quant ranges, as the quantiser's own input: a
  **precomputed calibration result** passed to `Quantizer.quantize()` in place of `calibrate()`. Nothing else in
  the static_wi8_ai8 recipe changes.
- `quantize_int8.py --ranges-from qat_best.pt --int8-name <prefix>`: uses it, and keeps the freshly calibrated
  export alongside.
- **The mapping is structural and checked.** The QAT graph's fake-quant points fq_0..fq_71 are paired in graph order
  with the TFLite input and its 71 op outputs. Every pair must agree on op kind and channel count, or the export
  fails. fq_69/70/71 are the concat (192 ch), conv_cat (48 ch) and the output conv (12 ch).
  - A numeric cross-check at full size needs more than 8 GB (keeping every FP32 intermediate). That is what crashed
    WSL. Under the 8 GB cgroup cap it was OOM-killed safely, so it was dropped in favour of the checks below.
- **Exported vs QAT, all checked:**
  - all 72 activation scales and zero points equal the fake-quant formula (worst scale difference 8e-8, zero points
    identical, sigmoids at 1/256 / −128);
  - all 22 int8 weight tensors equal the simulation's (the output conv after its depth-to-space channel permutation);
  - bias rounding is under 0.005 of an output step.
- Memory: every job ran under `systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0` (enforcement tested).
  The peak was 4.7 GB.

## Step 2, the sanity gate: not met (1.27 dB short of the 0.3 dB bar), and why

| 30 test pages, vs r2 FP16 + finish | PSNR |
|---|---|
| training fake-quant, best checkpoint | 41.36 dB |
| exported INT8, QAT ranges | **40.10** (worst 36.15) |
| exported INT8, fresh calibration (before) | 38.65 |

The cause was found, and it is not the mapping:
- **Not geometry.** The fake-quant model run through the app's exact cut-and-stitch scores the same as at full width
  (41.78 dB on 10 pages).
- **Not the sigmoid.** The INT8 LOGISTIC kernel is exact: 0 steps from a true sigmoid of its own input, with and
  without XNNPACK.
- **The cause: the conv arithmetic.** The training simulation computes each conv in float with a float bias and
  rounds once. The real INT8 conv accumulates in int32 and requantises with fixed-point arithmetic. They differ by
  1 step on about 1% of pixels (from fq_2 on).
- **Why that matters so much here.** This model's convs feeding the sigmoids have wide ranges (fq_2 spans ±62: 0.51
  per step). The steep sigmoid turns a 1–2 step slip into a 32–64 step error (fq_3: up to 64), and it compounds
  downstream.
- **To close it:** make the training simulate integer conv arithmetic, or penalise wide pre-sigmoid ranges. That is a
  training change (another cloud run), not an export change. Scoring went ahead on that basis.
- Diagnosis scripts: `experiments/exp23/diag/`.

## INT8 against its own FP32 (the quantiser's 5 exam crops)

| model | 384x720 | 384x800 | 384x876 |
|---|---|---|---|
| Exp 22, fresh calibration (shipped) | 38.92 | 39.25 | 38.02 |
| Exp 22, QAT ranges | 36.89 | 36.99 | 37.13 |
| Exp 23, fresh calibration | 34.65 | 34.40 | 34.55 |
| Exp 23, QAT ranges | 33.87 | 33.98 | 34.29 |

This number drops with QAT ranges for both models, yet both score better on real pages. **For a QAT model it measures
the wrong thing.** A QAT model's FP32 output is not its target: its weights were trained for the INT8 behaviour. A
fresh calibration fits the FP32 activations more closely, but not the ranges the weights were trained for.

## AOT for MT6989

`hdfyer-2x-s-qatfin-qr` and `hdfyer-2x-s-qat-qr`: **74/74 ops, 1 partition, all 3 shapes** (`compile_qr.log`).

## The 20 exam pages (CPU INT8, byte-identical to the tablet's CPU path)

| vs (a) GPU FP16 + finish | PSNR mean (worst) | LPIPS mean (worst) |
|---|---|---|
| Exp 22 QAT + finish, shipped (fresh calibration) | 40.51 (37.48) | 0.0244 (0.0678) |
| Exp 22 QAT + finish, QAT ranges | 41.31 (38.11) | 0.0210 (0.0640) |
| Exp 23 raw, fresh calibration (before) | 39.36 (36.86) | 0.0314 (0.1051) |
| **Exp 23 raw, QAT ranges** | **41.28 (38.07)** | **0.0178 (0.0544)** |

| style | Exp 23 raw, QAT ranges | Exp 22 + finish, shipped | Exp 22 + finish, QAT ranges |
|---|---|---|---|
| A | 41.91 / 0.0082 | 40.93 / 0.0135 | 42.24 / 0.0105 |
| B | 42.06 / 0.0081 | 41.24 / 0.0110 | 42.20 / 0.0088 |
| C | 41.66 / 0.0120 | 41.15 / 0.0174 | 41.76 / 0.0150 |
| D | 41.21 / 0.0438 | 40.40 / 0.0544 | 40.81 / 0.0500 |
| E | 39.55 / 0.0167 | 38.83 / 0.0255 | 39.53 / 0.0207 |

(PSNR / LPIPS against GPU FP16 + finish.) Exp 23 raw against (b), Exp 22 + finish: 39.47 dB / 0.0159 against the
shipped export; 40.45 / 0.0115 against the QAT-range one. Full tables: `fixed/compare.md`,
`fixed_vs_exp22qr/compare.md`.

## Crops: set D's dark areas

- **Same spots as the first comparison:** `fixed/crops_same_spots/`. Four panels each: Exp 22 + finish | Exp 23
  fresh | Exp 23 QAT ranges | GPU FP16 + finish. The index includes a dark-area grain measure.
- **Visually:** the coloured blotches of the fresh calibration are gone. At actual size the QAT-range output looks
  like Exp 22 + finish. Zoomed 3× and brightened 3× (`D_000_s2_zoom_bright.png`), both show the same fine grain;
  GPU FP16 + finish is smoother than either.
- **Dark-area grain, D_007 spot 1** (mean neighbour difference, levels): Exp 22 + finish 0.62, Exp 23 fresh 0.80,
  **Exp 23 QAT ranges 0.58**, GPU FP16 0.32. The other D spots show the same pattern.
- **Crops picked by the new model's own worst spots:** `fixed/crops/`.

## Next

1. On the tablet: `hdfyer-2x-s-qatfin-qr` on the NPU (AOT), against the CPU INT8 pages here. MediaTek's integer
   rounding may differ again.
2. To close the sanity gap (and likely gain about 1 dB): a QAT run that simulates integer conv requantisation, or
   that regularises the wide pre-sigmoid ranges.
3. Ship Exp 22 re-exported with QAT ranges (+0.8 dB, LPIPS −14%, no retraining) if Exp 23 isn't adopted.
