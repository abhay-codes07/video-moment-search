"""Print the rejection features for calibration and held-out queries.

    python tools/calibrate.py --index index --queries queries.json eval/calibration_queries.json

For every query: the candidate answer, the weakest phrase score and the worst
colour-swap margin, and what the current thresholds decide.  Then a summary per
split.  Calibration = ids starting with C plus ids up to Q13; everything else
is held out.  Thresholds live in vsearch/verify.py and were set by hand from
the calibration rows only (see NOTES.md).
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
from vsearch.verify import decide, evidence  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--queries", required=True, nargs="+")
    ap.add_argument("--labels", default="eval/labels.json")
    ap.add_argument("--calibration-prefix", default="C")
    ap.add_argument("--calibration-upto", default="Q13")
    a = ap.parse_args()

    idx = Index(a.index)
    enc = Encoder(idx.meta["model_id"])
    labels = json.loads(Path(a.labels).read_text())
    queries = [q for p in a.queries for q in json.loads(Path(p).read_text(encoding="utf-8"))]
    rows = []
    for q in queries:
        text = split_temporal(clean_query(q["text"]))[0]
        sm, _ = score_query(idx, enc.encode_texts([text])[0], DEFAULT_REGION_WEIGHT, DEFAULT_SMOOTH)
        b = int(np.argmax(sm))
        ev = evidence(idx, enc, text, b)
        accept, reason = decide(ev)
        calib = q["id"].startswith(a.calibration_prefix) or q["id"] <= a.calibration_upto
        label = labels[q["id"]]
        positive = label != "NOT_FOUND"
        vid, t = idx.video_ids[idx.frame_video[b]], float(idx.frame_time[b])
        right = positive and vid in label and any(lo <= t <= hi for lo, hi in label[vid])
        rows.append((calib, positive, accept, right))
        cm = "  n/a " if ev["colour_margin"] is None else f'{ev["colour_margin"]:+.3f}'
        print(f'{q["id"]} {"cal " if calib else "held"} {"POS" if positive else "NEG"} '
              f'{vid}@{t:5.1f}{"*" if right else " "} full={sm[b]:.3f} min_phrase={ev["min_phrase"]:.3f} '
              f'colour={cm} -> {"FOUND    " if accept else "NOT_FOUND"} {reason if not accept else ""}')
    print("(* = candidate frame is inside the labelled interval)")
    for name, sel in (("calibration", True), ("held-out", False)):
        r = [x for x in rows if x[0] == sel]
        pos, neg = [x for x in r if x[1]], [x for x in r if not x[1]]
        print(f"{name}: false matches rejected {sum(not x[2] for x in neg)}/{len(neg)}; "
              f"genuine kept {sum(x[2] for x in pos)}/{len(pos)}; "
              f"genuine kept with a correct frame {sum(x[2] and x[3] for x in pos)}/{len(pos)}")


if __name__ == "__main__":
    main()
