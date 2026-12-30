# Natural-language moment search over a video archive

Index a folder of videos once, then answer text queries with one frame each
(video ID + timestamp in seconds from the start of that file).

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

**Score** is the cosine similarity between the L2-normalised text embedding and
the frame embedding, averaged over the frame and its two temporal neighbours
(triangular weights 1-2-1). Range is [-1, 1]; with SigLIP 2 unrelated frames sit
near 0.00-0.08 and good matches near 0.10-0.18. It is a ranking score, not a
probability.

Optional flags: `index --fps 2 --model <hf id> --device cpu|cuda --batch-size 16`,
`search --smooth 1 --stats stats.json`.

Extras:

    python tools/contact_sheet.py --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg
    python tools/inspect_scores.py --index index --queries queries.json     # score curves + top-k

## What is in the repository

| Path | Purpose |
|---|---|
| `main.py` | CLI (`index`, `search`) |
| `vsearch/video.py` | frame sampling with exact presentation timestamps (PyAV) |
| `vsearch/model.py` | encoder wrapper, query clean-up |
| `vsearch/index.py` | build / load the on-disk index |
| `vsearch/search.py` | scoring, temporal smoothing, answer writing |
| `tools/` | contact sheet and score-inspection helpers |
| `answers.json`, `contact_sheet.jpg` | results on the supplied Checkpoint 1 clips |
| `NOTES.md` | design choices, measurements, failure analysis |
| `AGENT_LOG.md` | how the coding agent was instructed and checked |
| `CHANGELOG.md` | changes per checkpoint |

Footage, indexes and model weights are not committed.

## Credits

- Model: SigLIP 2 (`google/siglip2-base-patch16-384`, Apache-2.0), loaded through Hugging Face `transformers`.
- Footage: MEVA dataset, Kitware Inc. and IARPA, CC BY 4.0, https://mevadata.org/ (excerpts prepared by AI2SEE; not redistributed here).
- No code was copied from other projects; the code was written with an AI coding agent (see `AGENT_LOG.md`).
