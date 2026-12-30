"""Debug helper: print the per-second score curve and top-k frames per query.

    python tools/inspect_scores.py --index index --queries queries.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.index import Index  # noqa: E402
from vsearch.model import Encoder, clean_query, split_temporal  # noqa: E402
from vsearch.search import smooth_per_video  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--smooth", type=int, default=1)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--raw-text", action="store_true", help="do not strip the leading verb")
    a = ap.parse_args()

    idx = Index(a.index)
    enc = Encoder(idx.meta["model_id"])
    for q in json.loads(Path(a.queries).read_text(encoding="utf-8")):
        text = q["text"] if a.raw_text else split_temporal(clean_query(q["text"]))[0]
        s = smooth_per_video(idx.emb @ enc.encode_texts([text])[0], idx.frame_video, a.smooth)
        print(f'\n{q["id"]}: {text}')
        for vi, vid in enumerate(idx.video_ids):
            m = idx.frame_video == vi
            sv, tv = s[m], idx.frame_time[m]
            # one value per 5 s bucket (max) gives a readable curve
            buckets = [f"{sv[(tv >= b) & (tv < b + 5)].max():.3f}" for b in range(0, int(tv.max()) + 1, 5)]
            print(f"  {vid} max/5s: {' '.join(buckets)}")
        for i in np.argsort(-s)[: a.topk]:
            print(f"  top: {idx.video_ids[idx.frame_video[i]]} @ {idx.frame_time[i]:6.2f}s  {s[i]:.4f}")


if __name__ == "__main__":
    main()
