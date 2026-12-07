# Exp 23: QAT with the finish baked into the model (prep)

**Question.** Can the INT8 NPU model draw the finished look itself, so the separate CPU finish (Exp 21: edge-masked
USM 1.0 / r0.8, then `cleanup_near_black`) can be dropped on the desktop and in the app?

**Status.** Prepared and smoke-tested on the laptop. The cloud run has not been rented yet.

## What the finish costs today (`time_finish.py` → `finish_cost.json`)

| Where | Per page | Per 2× Mpx | Per strip | Share of page time |
|---|---|---|---|---|
| Desktop, production setting (1 OpenCV thread per finishing worker, 40 training pages, RTX 4060 laptop, 20 cores) | 255 ms median (296 p90) | 17.8 ms | 29 ms per 512-row desktop strip | runs on 4 workers in parallel with the GPU |
| Tablet, GPU engine (Kotlin finish, 4 threads; HDFyer-Mobile Phase 0b, 20 exam pages, no reader running) | 547 ms median (1195 max) | 68 ms | 63 ms per model run | 25% |

On the NPU the model itself is faster than on the GPU (about 45 ms per strip compared with 163 ms in the Phase 0b GPU
run), so there the finish's share of a page is larger still.

## Pieces

| File | What it does |
|---|---|
| `time_finish.py` | The measurement above. |
| `finish_targets.py` | The exact Exp 21 finish (production's `hdfyer.render.finish`) on the 548 training teacher pages → `data/teacher/ultrasharp-2x-finished/training-v3/`, with `manifest.json` (settings, code sha256, git commit, sha256 of every output). Never test or exam pages. |
| `qat.py` | Exp 22's QAT script with finished targets. `bank`: Exp 22's exact patch positions; targets from the finished teacher; a third array of r2 FP16 + finish (whole pages through r2 in the app's strips, finished whole, then cut). `train`: starts from Exp 22's `qat_best.pt` (weights and activation ranges); loss L1 + 0.5 × edge-L1 vs the finished teacher + 0.2 × L1 vs r2 + finish. `score`: raw INT8 output vs r2 + finish and vs the finished teacher; the best by PSNR vs r2 + finish. |
| `qat_job.py` | The vastrun job (Exp 22's, with this bank and the starting checkpoint). |
| `export_check.sh` | A checkpoint through HDFyer-Mobile's INT8 + AOT path under its own name, and the 74/74-ops, 1-partition check. |

## Laptop smoke (2026-10-24)

- **Targets:** 548 pages finished in 257 s (`data/teacher/ultrasharp-2x-finished`, 5.7 GB). Three spot-checked pages
  are byte-identical to a fresh recompute. The finish moves the teacher 0.5–1.0 levels on average per page.
- **Bank:** 21,920 patches, the same positions as Exp 22's bank (500 sampled input patches identical), plus the
  finished targets and r2 FP16 + finish. Finished vs raw teacher patches: 1.15 levels. r2 + finish vs the finished
  teacher: 1.89 levels. 7.4 GB in total.
- **50 steps from Exp 22's best** (RTX 4060 laptop, 2.6 steps/s, 40 pages' patches): the loss falls steadily,
  0.0255 → 0.0230. L1 vs the finished teacher drops 3.03 → 2.75 levels, and vs r2 + finish 2.47 → 2.16.
- **Score, 3 test pages, raw INT8 fake-quant output with no finish applied:** PSNR vs r2 + finish goes from 35.94 dB at
  step 0 (Exp 22's best, unfinished) to 38.89 dB at step 50. PSNR vs the finished teacher goes from 33.48 to 34.75 dB.
- **Export** (`export_check.sh`, name `hdfyer-2x-s-qatfin-smoke`): v2raw FP32 → static INT8 (100 training pages) →
  AOT for MT6989. **All three shapes compile 74/74 ops into 1 partition.**
- **To watch:** this checkpoint's INT8 model is 36.6–36.7 dB from its own FP32 model (5 exam crops). Exp 22's
  shipped QAT model is at 38.0–39.3 dB on the same check. A likely cause: training keeps Exp 22's activation ranges
  fixed while the finished targets push the outputs sharper, so the export's fresh calibration lands on different
  ranges. 50 steps is too few to tell. After the cloud run, run `export_check.sh` on its `qat_best.pt` and compare
  this number. If the gap stays, rerun with `--recalibrate`, or recalibrate midway (not built yet).

## Cloud run (not rented yet)

```bash
cd ManwhaHDFyer          # the repository root
venv/bin/python experiments/exp23/qat_job.py --auto --gpus RTX_5090 --max-usd 3 --max-hours 4 --train-minutes 45
```

The dry run uploads 8.2 GB and rents 40 GB of disk. Exp 22's comparable run took 37 min of training and cost $0.71.
This one uploads twice as much, so expect roughly $1–1.5. Afterwards:
`experiments/exp23/export_check.sh outputs/exp23/cloud/qat_best.pt hdfyer-2x-s-qatfin`.
