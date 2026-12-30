"""Query a saved index."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .index import Index
from .model import Encoder, clean_query, split_temporal
from .verify import DEFAULT_COLOUR_MARGIN, DEFAULT_MIN_PHRASE, decide, evidence as phrase_evidence

DEFAULT_REGION_WEIGHT = 0.5
DEFAULT_SMOOTH = 2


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


def frame_scores(region_scores: np.ndarray, region_frame: np.ndarray, full_row: np.ndarray,
                 region_weight: float) -> tuple[np.ndarray, np.ndarray]:
    """Combine per-region scores (R,) into one score per frame.

    score = (1 - w) * full_frame + w * best_region, where best_region is the
    highest-scoring region of that frame (the full frame itself counts, so a
    frame with no crops keeps its full-frame score).  The full frame carries
    scene context; a crop carries detail about a small subject.
    Returns (frame score, row index of the best region per frame).
    """
    g = region_scores[full_row]
    if region_weight <= 0 or len(region_scores) == len(full_row):
        return g, full_row.copy()
    order = np.argsort(region_scores, kind="stable")          # ascending: last write wins
    best_row = full_row.copy()
    best_row[region_frame[order]] = order
    best = region_scores[best_row]
    return (1.0 - region_weight) * g + region_weight * best, best_row


def score_query(idx: Index, qv: np.ndarray, region_weight: float, smooth: int):
    rs = idx.emb @ qv                                          # cosine similarity per region
    fs, best_row = frame_scores(rs, idx.region_frame, idx.full_row, region_weight)
    return smooth_per_video(fs, idx.frame_video, smooth), best_row


def run_search(index_dir: str, queries_path: str, out_path: str, device: str = "auto",
               smooth: int = DEFAULT_SMOOTH, stats_path: str | None = None,
               region_weight: float = DEFAULT_REGION_WEIGHT,
               evidence_path: str | None = None, reject: bool = True,
               min_phrase: float = DEFAULT_MIN_PHRASE,
               colour_margin: float = DEFAULT_COLOUR_MARGIN) -> list[dict]:
    t0 = time.perf_counter()
    idx = Index(index_dir)
    enc = Encoder(idx.meta["model_id"], device)
    t_load = time.perf_counter() - t0

    queries = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    enc.encode_texts(["warm up"])  # first call pays one-off allocation costs

    answers, evidence, lat = [], [], []
    for q in queries:
        t1 = time.perf_counter()
        event, _relation, _context = split_temporal(clean_query(q["text"]))
        qv = enc.encode_texts([event])[0]
        sm, best_row = score_query(idx, qv, region_weight, smooth)
        best = int(np.argmax(sm))
        accept, reason, ev = True, "not checked", None
        if reject:
            ev = phrase_evidence(idx, enc, event, best)
            accept, reason = decide(ev, min_phrase, colour_margin)
        lat.append(time.perf_counter() - t1)
        if accept:
            answers.append({
                "id": q["id"],
                "status": "FOUND",
                "video_id": idx.video_ids[int(idx.frame_video[best])],
                "time_s": round(float(idx.frame_time[best]), 2),
                "score": round(float(sm[best]), 4),
            })
        else:
            answers.append({"id": q["id"], "status": "NOT_FOUND"})
        evidence.append({
            "id": q["id"], "decision": reason,
            "candidate": {"video_id": idx.video_ids[int(idx.frame_video[best])],
                          "time_s": round(float(idx.frame_time[best]), 2),
                          "score": round(float(sm[best]), 4)},
            "box": [round(float(v), 4) for v in idx.region_box[int(best_row[best])]],
            "phrases": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}
                        for d in ev["items"]] if ev else None,
        })

    Path(out_path).write_text(json.dumps(answers, indent=2), encoding="utf-8")
    if evidence_path:
        Path(evidence_path).write_text(json.dumps(evidence, indent=2), encoding="utf-8")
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
