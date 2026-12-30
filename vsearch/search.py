"""Query a saved index."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .index import Index
from .model import Encoder, clean_query, split_temporal


def smooth_per_video(scores: np.ndarray, frame_video: np.ndarray, radius: int) -> np.ndarray:
    """Triangular moving average along time, never mixing two videos.

    A single-frame spike is usually a spurious match; an event that really
    happens stays high for several consecutive samples.  Smoothing also moves
    the arg-max toward the middle of an action instead of its first/last frame.
    """
    if radius <= 0:
        return scores
    k = np.arange(1, radius + 2, dtype=np.float32)
    kernel = np.concatenate([k, k[-2::-1]])
    out = np.empty_like(scores)
    for v in np.unique(frame_video):
        m = frame_video == v
        s = scores[m]
        num = np.convolve(s, kernel, mode="same")
        den = np.convolve(np.ones_like(s), kernel, mode="same")  # edge-normalised
        out[m] = num / den
    return out


def run_search(index_dir: str, queries_path: str, out_path: str, device: str = "auto",
               smooth: int = 1, stats_path: str | None = None) -> list[dict]:
    t0 = time.perf_counter()
    idx = Index(index_dir)
    enc = Encoder(idx.meta["model_id"], device)
    t_load = time.perf_counter() - t0

    queries = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    enc.encode_texts(["warm up"])  # first call pays one-off allocation costs

    answers, lat = [], []
    for q in queries:
        t1 = time.perf_counter()
        event, _relation, _context = split_temporal(clean_query(q["text"]))
        qv = enc.encode_texts([event])[0]
        raw = idx.emb @ qv                       # cosine similarity per frame
        sm = smooth_per_video(raw, idx.frame_video, smooth)
        best = int(np.argmax(sm))
        lat.append(time.perf_counter() - t1)
        answers.append({
            "id": q["id"],
            "status": "FOUND",
            "video_id": idx.video_ids[int(idx.frame_video[best])],
            "time_s": round(float(idx.frame_time[best]), 2),
            "score": round(float(sm[best]), 4),
        })

    Path(out_path).write_text(json.dumps(answers, indent=2), encoding="utf-8")
    stats = {
        "queries": len(queries),
        "device": enc.device,
        "load_index_and_model_s": round(t_load, 2),
        "warm_query_latency_ms_mean": round(1000 * float(np.mean(lat)), 2) if lat else None,
        "warm_query_latency_ms_max": round(1000 * float(np.max(lat)), 2) if lat else None,
    }
    print(f"[search] {json.dumps(stats)}", flush=True)
    if stats_path:
        Path(stats_path).write_text(json.dumps(stats, indent=2))
    return answers
