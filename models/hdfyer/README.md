# HDFyer 2x models

Our own 2x upscalers, distilled from the production look (4x-UltraSharp, halved, before sharpening).
Weights are not committed (*.pth is gitignored); this card is.

Licence of the weights: CC BY-NC-SA 4.0 (non-commercial), which satisfies both upstream licences
(IllustrationJaNai V3: CC BY-NC 4.0; 4x-UltraSharp: CC BY-NC-SA 4.0). The code in
this repository is Apache-2.0; the weights are not covered by it.

Naming: `hdfyer-2x-<size>-r<run>.pth`
  2x    native output scale
  s     student size (s = SPAN S, 48 channels)
  r2    training run number in experiments/exp16/runs.csv

## hdfyer-2x-s-r2.pth  (current)
- Architecture: SPAN S, 2x (load with spandrel, as experiments/exp16/distill.py load_model)
- Initialised from: 2x_IllustrationJaNai_V3detail_SPAN_S_40k (IllustrationJaNai V3 by the-database, CC BY-NC 4.0,
  https://github.com/the-database/MangaJaNai/releases/tag/3.0.0)
- Teacher: 4x-UltraSharp by Kim2091 (CC BY-NC-SA 4.0, https://huggingface.co/Kim2091/UltraSharp), strips stitched,
  Lanczos-halved to 2x, no sharpening
- Parameters: 2,221,140 as trained; 410,700 once the re-parameterised layers are folded (what runs)
- Training: 548 comic/webtoon pages, 60k steps, L1 + edge loss 0.5, AdamW 2e-4, cosine to 1%, batch 32, bf16
- Source checkpoint: run_20261013_0044/ckpt/final.pth of the cloud run (the run folder was cleared on 2026-10-18; this file is that checkpoint, sha256 6f5b223f...)
- Evaluation: 150 pages from five series never used in training. Measured results for the on-device version are in
  https://github.com/Sidrawat11/hdfyer (MODEL_CARD.md)
- Known issues: smooths film grain / paper texture (L1 loss); slight colour wobble on blank areas
- Finish (hdfyer/render/finish.py): edge-masked unsharp mask, amount 1.0, radius 0.8, then near-black cleanup.
  Exp 21: raw output has 0.88 of the teacher's edge acutance; the finish brings it to 1.03 with no noise gain in flat
  areas (the previous plain USM, 0.3 at radius 0.5, reached 0.93). It cannot restore texture the model smooths away.
  The reference set of raw outputs is data/student/hdfyer-2x-s-r2-raw/ (experiments/exp21/make_student.py).
