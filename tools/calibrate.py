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
from vsearch.search import Searcher  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--queries", required=True, nargs="+")
    ap.add_argument("--labels", default="eval/labels.json")
    ap.add_argument("--calibration-prefix", default="C")
    ap.add_argument("--calibration-upto", default="Q13")
    a = ap.parse_args()

    srch = Searcher(a.index)
    idx = srch.idx
    labels = json.loads(Path(a.labels).read_text())
    queries = [q for p in a.queries for q in json.loads(Path(p).read_text(encoding="utf-8"))]
    rows = []
    for q in queries:
        ans, info = srch.answer(q)
        accept, reason = ans["status"] == "FOUND", info["decision"]
        vid, t, full = info["candidate"]["video_id"], info["candidate"]["time_s"], info["candidate"]["score"]
        scores = [p["score"] for p in info["phrases"]]
        margins = [p["colour_margin"] for p in info["phrases"] if p["colour_margin"] is not None]
        ev = {"min_phrase": min(scores), "colour_margin": min(margins) if margins else None}
        calib = q["id"].startswith(a.calibration_prefix) or q["id"] <= a.calibration_upto
        label = labels[q["id"]]
        positive = label != "NOT_FOUND"
        right = positive and vid in label and any(lo <= t <= hi for lo, hi in label[vid])
        rows.append((calib, positive, accept, right))
        cm = "  n/a " if ev["colour_margin"] is None else f'{ev["colour_margin"]:+.3f}'
        print(f'{q["id"]} {"cal " if calib else "held"} {"POS" if positive else "NEG"} '
              f'{vid}@{t:5.1f}{"*" if right else " "} full={full:.3f} min_phrase={ev["min_phrase"]:.3f} '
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
