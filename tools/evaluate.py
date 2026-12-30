"""Score answers.json against hand-labelled time intervals.

    python tools/evaluate.py --answers answers.json --labels eval/labels.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def judge(ans: dict, label) -> str:
    found = ans.get("status") == "FOUND"
    if label == "NOT_FOUND":
        return "FALSE MATCH" if found else "REJECTED (correct)"
    if not found:
        return "LOST (genuine match rejected)"
    spans = label.get(ans["video_id"])
    if spans is None:
        return "MISS (wrong video)"
    if any(a <= ans["time_s"] <= b for a, b in spans):
        return "HIT"
    return "MISS (wrong time)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, nargs="+")
    ap.add_argument("--labels", default="eval/labels.json")
    a = ap.parse_args()
    labels = json.loads(Path(a.labels).read_text())
    runs = [{x["id"]: x for x in json.loads(Path(p).read_text())} for p in a.answers]
    ids = [k for k in labels if not k.startswith("_") and any(k in r for r in runs)]
    hits = [0] * len(runs)
    for qid in ids:
        cells = []
        for i, run in enumerate(runs):
            if qid not in run:
                cells.append("-")
                continue
            x = run[qid]
            v = judge(x, labels[qid])
            hits[i] += v in ("HIT", "REJECTED (correct)")
            where = f'{x.get("video_id")}@{x.get("time_s")} {x.get("score")} ' if x.get("status") == "FOUND" else ""
            cells.append(where + v)
        print(f"{qid}: " + " | ".join(cells))
    for p, h in zip(a.answers, hits):
        print(f"{p}: {h}/{len(ids)} correct (hits + correct rejections)")


if __name__ == "__main__":
    main()
