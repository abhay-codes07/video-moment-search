# Natural-language moment search over a video archive

Index a folder of videos once, then answer text queries with one frame each
(video ID + timestamp in seconds from the start of that file).

Start with `REPORT.md` for results and measurements; `NOTES.md` has the full
history per checkpoint.

## Setup

    python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

Python 3.10+. Runs on CPU; uses CUDA or MPS automatically when the installed
`torch` supports it. The model weights (~1.5 GB) are downloaded from the
Hugging Face Hub on first use.

## Run

    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

`videos/` holds files named `<video_id>.mp4`. `queries.json` is a JSON array of
`{"id", "text"}`. `answers.json` gets exactly one object per query:

    {"id": "Q02", "status": "FOUND", "video_id": "V2", "time_s": 19.0, "score": 0.1787}

**Score** = `0.5 * cos(text, full frame) + 0.5 * cos(text, best region of that
frame)`, then smoothed over neighbouring samples of the same video (triangular
window, radius 2 = +/-1 s). Regions are the full frame plus zoomed crops around
moving subjects. Range is [-1, 1]; with SigLIP 2 unrelated frames sit near
0.00-0.08 and good matches near 0.10-0.18. It is a ranking score, not a
probability.

A query is answered `{"id": ..., "status": "NOT_FOUND"}` when the evidence
check in `vsearch/verify.py` fails: some phrase of the query scores below 0.055
near the best frame, or a different colour fits a colour phrase better by more
than 0.021. Scores of FOUND answers are unchanged by the check.

Optional flags: `index --fps 2 --model <hf id> --device cpu|cuda --batch-size 32
--no-motion --tiles 3x2`, `search --smooth 2 --region-weight 0.5 --stats stats.json
--evidence evidence.json --no-reject --no-order --no-text-batching --min-phrase 0.055
--colour-margin -0.021`, and `index --crops auto|full|light|none`.

Queries of the form "X after Y", "X before Y" or "After Y, X" return a frame of
X on the stated side of Y in the same video.

Reproduce Checkpoint 1 exactly: `git checkout checkpoint-1`, or on the current
code `index --no-motion` and `search --region-weight 0 --smooth 1`.

Extras:

    python tools/contact_sheet.py --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg
    python tools/inspect_scores.py --index index --queries queries.json --labels eval/labels.json
    python tools/evaluate.py --answers results/baseline_cp1_answers.json answers.json
    python tools/compare_sheet.py --videos videos --queries queries.json --before results/baseline_cp1_answers.json --after answers.json --evidence results/cp2_evidence.json --out results/before_after.jpg
    python tools/bench.py --index index --queries queries.json --passes 5 --out results/bench_cp4.json
    python tools/calibrate.py --index index --queries queries.json eval/calibration_queries.json
    python -m pytest -q

## What is in the repository

| Path | Purpose |
|---|---|
| `main.py` | CLI (`index`, `search`) |
| `vsearch/video.py` | frame sampling with exact presentation timestamps (PyAV) |
| `vsearch/model.py` | encoder wrapper, query clean-up |
| `vsearch/motion.py` | motion-guided subject crops (background median, blobs) |
| `vsearch/index.py` | build / load the on-disk index |
| `vsearch/search.py` | scoring, temporal smoothing, answer writing |
| `vsearch/verify.py` | phrase and colour evidence checks, NOT_FOUND decision |
| `tools/` | contact sheet, before/after sheet, score inspection, evaluation |
| `tests/` | fast tests for the failures that were investigated |
| `eval/labels.json` | hand-labelled answer intervals, used only for measurement |
| `answers.json`, `contact_sheet.jpg` | current results on all supplied clips and queries |
| `results/` | frozen baseline answers per checkpoint, evidence files, before/after sheets |
| `eval/calibration_queries.json` | negative queries written for threshold calibration |
| `REPORT.md` | final two-page report (Checkpoint 4) |
| `NOTES.md` | design choices, measurements, failure analysis per checkpoint |
| `AGENT_LOG.md` | how the coding agent was instructed and checked |
| `CHANGELOG.md` | changes per checkpoint |

Footage, indexes and model weights are not committed.

## Credits

- Model: SigLIP 2 (`google/siglip2-base-patch16-384`, Apache-2.0), loaded through Hugging Face `transformers`.
- Footage: MEVA dataset, Kitware Inc. and IARPA, CC BY 4.0, https://mevadata.org/ (excerpts prepared by AI2SEE; not redistributed here).
- No code was copied from other projects; the code was written with an AI coding agent (see `AGENT_LOG.md`).
