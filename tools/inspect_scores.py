"""Debug helper: score curve, top-k frames and (with --labels) the margin per query.

    python tools/inspect_scores.py --index index --queries queries.json [--labels eval/labels.json]

Margin = best score inside the labelled interval minus best score outside it.
Positive means the answer is right; the size says how safely.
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
from vsearch.search import DEFAULT_REGION_WEIGHT, DEFAULT_SMOOTH, score_query  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--smooth", type=int, default=DEFAULT_SMOOTH)
    ap.add_argument("--region-weight", type=float, default=DEFAULT_REGION_WEIGHT)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--raw-text", action="store_true", help="score the query text unchanged")
    ap.add_argument("--quiet", action="store_true", help="margins only")
    a = ap.parse_args()

    idx = Index(a.index)
    enc = Encoder(idx.meta["model_id"])
    labels = json.loads(Path(a.labels).read_text()) if a.labels else {}
    total = 0.0
    for q in json.loads(Path(a.queries).read_text(encoding="utf-8")):
        text = q["text"] if a.raw_text else split_temporal(clean_query(q["text"]))[0]
        s, _ = score_query(idx, enc.encode_texts([text])[0], a.region_weight, a.smooth)
        line = f'{q["id"]}'
        if q["id"] in labels:
            inside = np.zeros(len(s), dtype=bool)
            for vid, spans in labels[q["id"]].items():
                if vid in idx.video_ids:
                    v = idx.frame_video == idx.video_ids.index(vid)
                    for lo, hi in spans:
                        inside |= v & (idx.frame_time >= lo) & (idx.frame_time <= hi)
            if inside.any() and (~inside).any():
                margin = float(s[inside].max() - s[~inside].max())
                total += margin
                line += f"  margin {margin:+.4f}"
        if a.quiet:
            print(line)
            continue
        print(f"\n{line}: {text}")
        for vi, vid in enumerate(idx.video_ids):
            m = idx.frame_video == vi
            sv, tv = s[m], idx.frame_time[m]
            buckets = [f"{sv[(tv >= b) & (tv < b + 5)].max():.3f}" for b in range(0, int(tv.max()) + 1, 5)]
            print(f"  {vid} max/5s: {' '.join(buckets)}")
        for i in np.argsort(-s)[: a.topk]:
            print(f"  top: {idx.video_ids[idx.frame_video[i]]} @ {idx.frame_time[i]:6.2f}s  {s[i]:.4f}")
    if labels:
        print(f"sum of margins: {total:+.4f}")


if __name__ == "__main__":
    main()
