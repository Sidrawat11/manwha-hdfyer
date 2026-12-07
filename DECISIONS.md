# Decisions

Changes made in December 2026 to bring this repository's public face up to date. Written for Parth Rawat, who reviews and
pushes them.

## Licence: MIT to Apache-2.0

- **Who wrote the history?** Every commit is authored by Parth Rawat, under one of two addresses (85 under a personal address,
  3 under the GitHub no-reply address). Three commits were made through the GitHub web interface, so their committer is
  GitHub. 68 commits carry a `Co-Authored-By` trailer for an AI assistant (Claude). AI co-authorship counts as Parth Rawat's for
  this purpose. No other human authored or co-authored a commit, so the relicensing went ahead.
- **What changed**: `LICENSE` is now the Apache-2.0 text, `pyproject.toml` declares `Apache-2.0`, and the README says so.
- **Earlier releases stay MIT.** Anything published while the repository said MIT can still be used under MIT.
- **Model weights are not code.** They are CC BY-NC-SA 4.0 (see `models/hdfyer/README.md`) and were never covered by MIT
  or Apache-2.0.

## README

- Rewritten for the project as it is now: the desktop pipeline, the distilled student, and a prominent link to the
  on-device repository.
- **Numbers**: only the approved figures from the on-device measurements, as in the model repository
  (`Sidrawat11/hdfyer`, `DECISIONS.md` maps each one to its source file). The desktop speed timings, the speed and
  quality charts, and the old "about 2 million parameters" (the unfolded training-time count) were taken out. The
  charts are still in `assets/`, with their metadata stripped.
- **Where pages come from**: "downloaded by reader apps" became "CBZ comic archives". The reader-app integration item
  was removed from the roadmap.
- **Credits**: 4x-UltraSharp and IllustrationJaNai V3 are credited with their authors, licences and official pages.
  Each upstream credit states the licence its own page states (checked 6 December 2026, see "Upstream licences"
  below): IllustrationJaNai V3, CC BY-NC 4.0; 4x-UltraSharp, CC BY-NC-SA 4.0. The weights here are CC BY-NC-SA 4.0,
  which satisfies both.
- **Clone URL**: `https://github.com/Sidrawat11/manwha-hdfyer.git` matches the GitHub remote, so it was kept.
- **GitHub description** (not part of the repository; Parth Rawat changes it): it still says "custom FP16 RRDBNet inference
  engine", which describes the old Real-ESRGAN pipeline. Suggested replacement: "Desktop pipeline and training code
  for HDFyer, a small distilled 2x upscaler for comic and webtoon pages (CBZ in, CBZ out, NVIDIA GPU). On-device
  version: Sidrawat11/hdfyer". Command: `gh repo edit Sidrawat11/manwha-hdfyer --description "..."`.

## Upstream licences (checked 6 December 2026)

| Model | Where | What it states |
|---|---|---|
| IllustrationJaNai V3 (2x SPAN-S) | the author's repository, https://github.com/the-database/MangaJaNai/blob/main/LICENSE | "Attribution-NonCommercial 4.0 International" (CC BY-NC 4.0). The file read CC BY-NC-SA 4.0 when it was created (July 2023) and was changed to CC BY-NC 4.0 on 12 June 2024; the V3 release (https://github.com/the-database/MangaJaNai/releases/tag/3.0.0, November 2025) came after the change and its notes state no other licence. |
| IllustrationJaNai V3 | OpenModelDB | No V3 entry. Its IllustrationJaNai entries are V1 models (CC-BY-NC-SA-4.0, from before the change). |
| 4x-UltraSharp | the author's model page, https://huggingface.co/Kim2091/UltraSharp | "License: CC BY-NC-SA 4.0" (also its metadata, `cc-by-nc-sa-4.0`) |
| 4x-UltraSharp | OpenModelDB, https://openmodeldb.info/models/4x-UltraSharp | CC-BY-NC-SA-4.0 |

Neither states ND or an unclear licence.

## Cleaned in the current tree

| What | Where | Change |
|---|---|---|
| Series names in page paths | `experiments/exp21/pages.json` | Training pages listed by chapter hash only. |
| Personal paths | `experiments/exp23/diag/*.py`, `experiments/exp23/README.md`, `experiments/run_exp06_split_vs_full.bat` | Relative paths; the diagnosis scripts run from the repository root with HDFyer-Mobile next to it. |
| Words about where pages come from | `.gitignore`, `experiments/data/rebuild_datasets.py`, `experiments/exp21/README.md`, `experiments/make_compare.py` | Reworded ("CBZ comic archives", "credit pages", "original"). |
| Image metadata | `assets/**/*.png` | PNG text chunks removed (they only named the plotting library). |
| Local demo inputs | `.gitignore` | `lowres/` ignored. |

## Found in history, not changed

Rewriting history needs Parth Rawat's decision. Summary of what the full-history scan found (the scan prints where a hit is,
never the matched term):

- **Already public (pushed to `origin/main`)**:
  - Two page images, `tests/og.png` (720 × 2400) and `tests/upscaled.png` (1440 × 4800), added in March 2026 and
    removed in April 2026.
  - Series names in older versions of `README.md` (example commands naming a chapter folder), `.gitignore`,
    `mvp_upscaler.py` / `legacy/mvp_upscaler.py`, `experiments/exp01_tapestry.py` and `experiments/exp21/pages.json`.
  - A personal path in `experiments/run_exp06_split_vs_full.bat`.
  - Parth Rawat's personal e-mail address as the author of 85 commits.
- **Local only (the 7 commits not yet pushed)**: personal paths in `experiments/exp23/diag/*.py` and
  `experiments/exp23/README.md`, and one commit message with a personal path. Pushing these commits as they are would
  publish those paths, even though the new commit removes them from the tree.
- **Recommendation**: rewrite history before the next push (for example with `git filter-repo`: drop the two images,
  replace the series names and paths, optionally map the author e-mail to the no-reply address), then force-push. A
  rewrite cannot remove copies already cloned or cached, but it stops the repository itself from serving them.

## GPL check

The tracked files were compared line by line with MangaJaNaiGUI, MangaJaNaiCLI and MangaJaNaiTRT (GPL-3.0). The only
shared lines are TensorRT API idioms of one or two lines (`builder.create_builder_config()`,
`builder.build_serialized_network(network, config)`, `config.add_optimization_profile(profile)`) in
`hdfyer/digest/trt.py` and `experiments/exp19/`. That is the API used as documented, not copied code.

## History rewrite, prepared locally (Phase A, 6 December 2026)

This repository's history was rewritten with `git filter-repo`, in a fresh clone of the local working copy, so the
unpushed commits are included. Nothing has been pushed yet: replacing the GitHub repository is Phase B and waits for
Parth Rawat. The old history is kept in `~/hdfyer-archive/2026-12-06/` (mirrors of the GitHub repository and of the local
working copy).

- **Removed from every commit**: `tests/og.png` and `tests/upscaled.png` (a page and its upscale).
  - The audit of every path ever added found no other page image, crop, CBZ, comparer, log or weights file.
  - The other images in history are charts: the five in `assets/`, plus `vram_vs_pixels.png` and
    `vram_vs_pixels_detailed.png`. Their only PNG text chunk names the plotting library.
- **Replaced in file contents and commit messages**:
  - Four series names became `series-x`.
  - Machine paths and the local user name became `~`, `.`, `../HDFyer-Mobile` and `user`.
  - The personal e-mail became the GitHub no-reply address.
  - The word for where pages came from became "comic" / "CBZ".
  - The rules live in a private file outside the repository, so the names are written nowhere here.
- **Identity**: every author and committer is `Parth Rawat <63117288+Sidrawat11@users.noreply.github.com>`. That covers the
  85 commits under the personal address, the 3 under the no-reply address, and the 3 committed by GitHub's web
  interface.
- **Verified over the full rewritten history** (90 commits, all branches and the tag):
  - The scrub check found 0 series/source/personal-term hits, 0 personal paths and 0 e-mail addresses. Five
    `@torch.no_grad()` decorators are flagged by the e-mail pattern; they are code, not addresses.
  - Its remaining hits are expected for this repository: the project's own name, the word "manhwa", and the chart
    images.
  - gitleaks found no leaks.
- **Final tree**: `main` is identical to the working copy's `main` before the rewrite (empty diff). This section was
  then added as a new commit.
  - On the `vastrun-port` branch, six files differ, all from the replacements: `.gitignore`, `README.md`,
    `experiments/data/rebuild_datasets.py`, `experiments/exp21/README.md`, `experiments/exp21/pages.json` and
    `experiments/run_exp06_split_vs_full.bat`.
  - The old tag `pre-restructure` was rewritten too, but it will not be pushed.
- **GitHub repository at the time**: public; 0 stars, 0 forks, 0 watchers, 0 open issues, 0 pull requests (ever), no
  releases, one tag (`pre-restructure`).

## Phase B (6 December 2026, after Parth Rawat's "go B")

- **Forks**: 0, checked again just before deleting.
- **Repository replaced**: the GitHub repository was deleted and recreated, **private**, under the same name. Only the
  rewritten `main` was pushed.
  - `vastrun-port` is already contained in `main`, so nothing depends on it. It stays only in the local rewritten
    mirror.
  - No tags were pushed.
- **Description and topics**: the description is the replacement suggested above, with no Real-ESRGAN wording.
  Topics: super-resolution, image-upscaling, knowledge-distillation, tensorrt, pytorch, comics.
- **Local working copy**: only its `.git` was replaced, because the folder also holds the data, outputs, models and
  venv.
  - The old `.git` is in `~/hdfyer-archive/2026-12-06/ManwhaHDFyer.git-old` and can no longer be pushed from here.
  - The new `.git` is a clone of the new repository. `core.filemode=false` and `core.ignorecase=true` were carried
    over, as before.
  - Before the swap: branch `main`, clean, no untracked files.
  - After the swap: only `DECISIONS.md` differs from the new HEAD. It lacks the rewrite section added after the
    rewrite. It was left as it is.
- **Pre-commit hook** in the new `.git`: runs the scrub check (checker and blocklist outside the repository). It allows
  only this repository's expected hits (its own name, the word "manhwa", the chart images). It refused a staged file
  with a personal path in a test clone.
- **This section** was committed from a separate clone, so the working copy's files were not touched.

## The author's name (6 December 2026)

The author is Parth Rawat.
- **Files and history**: every "Sid" in the files and in the history was replaced with "Parth Rawat".
- **Commit identity**: every commit's author and committer is now
  `Parth Rawat <63117288+Sidrawat11@users.noreply.github.com>`. The e-mail address stays the GitHub no-reply one.
- **How**: `git filter-repo`, then `main` was force-pushed.
- **Backups**: the history before this change is in `~/hdfyer-archive/2026-12-06-before-name-change/`.
- **Scrub check**: the name was removed from its private personal-term list.
