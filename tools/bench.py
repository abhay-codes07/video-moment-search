"""Repeated-search benchmark.

    python tools/bench.py --index index --queries queries.json --passes 5 --out results/bench.json

Runs the baseline (`--no-text-batching`, one text-encoder call per phrase) and
the final code path (one call per query) in the same process, on the same
device, index and query list.  For each mode: one warm-up pass that is thrown
away, then `--passes` timed passes of the whole list.  Every query is timed
individually, from the raw query text to the finished answer (text encoding,
scoring, ordering and the rejection check included).  On CUDA the device is
synchronised before each clock read.  No embedding or answer is cached between
queries or passes.

Cold start is measured separately as the wall time of a fresh
`python main.py search` process for the whole list (interpreter start, imports,
model and index load, all queries, writing answers).  The OS file cache is warm
for the model weights; that is disclosed, not hidden.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vsearch.search import Searcher  # noqa: E402


def timed_passes(s: Searcher, queries: list[dict], passes: int) -> tuple[list[float], list[dict]]:
    for q in queries:                      # warm-up pass, not recorded
        s.answer(q)
    times, answers = [], []
    for p in range(passes):
        for q in queries:
            s.sync()
            t0 = time.perf_counter()
            ans, _ = s.answer(q)
            s.sync()
            times.append(time.perf_counter() - t0)
            if p == 0:
                answers.append(ans)
    return times, answers


def summarise(times: list[float]) -> dict:
    ms = np.asarray(times) * 1000
    return {"n": int(len(ms)), "median_ms": round(float(np.median(ms)), 2),
            "p95_ms": round(float(np.percentile(ms, 95)), 2),
            "mean_ms": round(float(ms.mean()), 2), "max_ms": round(float(ms.max()), 2)}


def cold_start(index: str, queries: str, extra: list[str]) -> float:
    with tempfile.TemporaryDirectory() as d:
        t0 = time.perf_counter()
        subprocess.run([sys.executable, str(ROOT / "main.py"), "search", "--index", index,
                        "--queries", queries, "--out", str(Path(d) / "a.json"), *extra],
                       check=True, capture_output=True, cwd=ROOT)
        return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-cold", action="store_true")
    a = ap.parse_args()

    queries = json.loads(Path(a.queries).read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    s = Searcher(a.index, a.device)
    s.sync()
    load_s = time.perf_counter() - t0

    report = {"device": s.enc.device, "model_id": s.idx.meta["model_id"],
              "queries": len(queries), "passes": a.passes, "warmup_passes": 1,
              "index": {k: s.idx.meta.get(k) for k in
                        ("frames_processed", "images_encoded", "index_bytes", "indexing_s",
                         "sample_fps", "crop_profile")},
              "in_process_load_s": round(load_s, 2), "caching": "none between queries or passes"}
    results = {}
    for name, batch in (("baseline_unbatched", False), ("final_batched", True)):
        s.batch_text = batch
        times, answers = timed_passes(s, queries, a.passes)
        results[name] = answers
        report[name] = summarise(times)
        print(name, report[name], flush=True)
    same = all({k: v for k, v in x.items() if k != "score"} == {k: v for k, v in y.items() if k != "score"}
               for x, y in zip(results["baseline_unbatched"], results["final_batched"]))
    dscore = max([abs(x["score"] - y["score"]) for x, y in
                  zip(results["baseline_unbatched"], results["final_batched"]) if "score" in x and "score" in y] or [0.0])
    report["answers_identical_except_score"] = bool(same)
    report["max_score_difference"] = round(float(dscore), 5)
    if not a.skip_cold:
        report["cold_start_s"] = {
            "baseline_unbatched": round(cold_start(a.index, a.queries, ["--no-text-batching", "--device", a.device]), 2),
            "final_batched": round(cold_start(a.index, a.queries, ["--device", a.device]), 2)}
        print("cold_start_s", report["cold_start_s"], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
