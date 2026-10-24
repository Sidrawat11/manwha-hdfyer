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
