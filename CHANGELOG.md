# Changelog

## Checkpoint 1
- `main.py index` / `main.py search` baseline: uniform 2 fps sampling, SigLIP 2
  (`google/siglip2-base-patch16-384`) frame embeddings, cosine scoring with
  1-2-1 temporal smoothing.
- Query clean-up: drop the leading imperative verb; score only the main clause
  of after/before/once queries.
- Contact sheet and score-inspection tools.

## Checkpoint 2
- Index stores several regions per frame: full frame plus motion-guided subject
  crops (`vsearch/motion.py`); optional grid tiles via `--tiles`.
- Score is now `0.5 * full frame + 0.5 * best region`; default smoothing radius
  1 -> 2. `--region-weight 0 --smooth 1` restores Checkpoint 1 scoring.
- New index layout (`region_frame.npy`, `region_box.npy`); Checkpoint 1 indexes
  still load.
- Added `results/baseline_cp1_answers.json` (frozen baseline on 13 queries),
  `results/before_after.jpg`, `results/cp2_evidence.json`, `eval/labels.json`,
  `tools/evaluate.py`, `tools/compare_sheet.py`, `tests/`.
- New dependency: `opencv-python-headless`.
- `answers.json` and `contact_sheet.jpg` now cover all four videos, 13 queries.

## Checkpoint 3
- `search` can answer `{"id": ..., "status": "NOT_FOUND"}`. Rule in
  `vsearch/verify.py`: weakest phrase below 0.055, or another colour beating
  the stated colour by more than 0.021. `--no-reject` restores Checkpoint 2
  answers; `--min-phrase` and `--colour-margin` override the thresholds.
- `--evidence` output now includes the candidate, phrase scores and decision.
- Added `eval/calibration_queries.json`, `tools/calibrate.py`,
  `results/baseline_cp2_answers.json`, `results/cp3_evidence.json`,
  `results/cp3_before_after.jpg`; `tools/evaluate.py` scores rejections.
- `answers.json` and `contact_sheet.jpg` cover 20 queries.
