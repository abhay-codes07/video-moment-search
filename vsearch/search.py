"""Query a saved index."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .index import Index
from .model import Encoder, clean_query, split_temporal
from .verify import (DEFAULT_COLOUR_MARGIN, DEFAULT_MIN_PHRASE, decide, evidence as phrase_evidence,
                     texts_needed)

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


def order_mask(context_scores: np.ndarray, frame_video: np.ndarray, frame_time: np.ndarray,
               relation: str, gap_s: float = 1.0, near_peak: float = 0.25) -> np.ndarray:
    """Frames eligible for "<event> after/before <context>".

    Per video, the context is taken to be happening wherever its score is
    within `near_peak` of the way from the video's peak down to its median.
    "after" keeps frames later than the *last* such moment, "before" keeps
    frames earlier than the *first* one (with a small gap).  Using the last /
    first moment, not the single best frame, matters when the context covers
    several events ("after the bus and bicycle are gone").
    If the rule would leave a video with no frames, that video is left
    unrestricted rather than silently dropped.
    """
    keep = np.ones(len(context_scores), dtype=bool)
    for v in np.unique(frame_video):
        m = np.flatnonzero(frame_video == v)
        c, t = context_scores[m], frame_time[m]
        peak, med = float(c.max()), float(np.median(c))
        active = t[c >= peak - near_peak * (peak - med)]
        ok = t > active.max() + gap_s if relation == "after" else t < active.min() - gap_s
        if ok.any():
            keep[m] = ok
    return keep


class TextBank:
    """Text embeddings for one query.

    With batching on, every string a query needs (event, context, phrases,
    colour variants) is encoded in a single forward pass.  With batching off,
    each request is encoded when it is first asked for, which is how the code
    worked up to Checkpoint 3.  Nothing is kept between queries.
    """

    def __init__(self, enc: Encoder, batch: bool):
        self.enc, self.batch, self.vecs, self.calls = enc, batch, {}, 0

    def prefill(self, texts: list[str]) -> None:
        if self.batch:
            self(list(dict.fromkeys(texts)))

    def __call__(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self.vecs]
        if missing:
            self.calls += 1
            for t, v in zip(missing, self.enc.encode_texts(missing)):
                self.vecs[t] = v
        return np.stack([self.vecs[t] for t in texts])


class Searcher:
    """Loads the index and model once; answers any number of queries."""

    def __init__(self, index_dir: str, device: str = "auto", smooth: int = DEFAULT_SMOOTH,
                 region_weight: float = DEFAULT_REGION_WEIGHT, reject: bool = True,
                 min_phrase: float = DEFAULT_MIN_PHRASE, colour_margin: float = DEFAULT_COLOUR_MARGIN,
                 order: bool = True, batch_text: bool = True):
        self.idx = Index(index_dir)
        self.enc = Encoder(self.idx.meta["model_id"], device)
        self.smooth, self.region_weight = smooth, region_weight
        self.reject, self.min_phrase, self.colour_margin = reject, min_phrase, colour_margin
        self.order, self.batch_text = order, batch_text
        self.enc.encode_texts(["warm up"])  # first call pays one-off allocation costs

    def sync(self) -> None:
        """Wait for queued GPU work so wall-clock timings are honest."""
        if self.enc.device == "cuda":
            import torch
            torch.cuda.synchronize()

    def answer(self, q: dict) -> tuple[dict, dict]:
        idx = self.idx
        event, relation, context = split_temporal(clean_query(q["text"]))
        use_order = bool(relation) and self.order
        bank = TextBank(self.enc, self.batch_text)
        bank.prefill([event] + ([context] if use_order else []) +
                     (texts_needed(event) if self.reject else []))

        sm, best_row = score_query(idx, bank([event])[0], self.region_weight, self.smooth)
        if use_order:
            cs, _ = score_query(idx, bank([context])[0], self.region_weight, self.smooth)
            eligible = order_mask(cs, idx.frame_video, idx.frame_time, relation)
            best = int(np.argmax(np.where(eligible, sm, -np.inf)))
        else:
            best = int(np.argmax(sm))

        accept, reason, ev = True, "not checked", None
        if self.reject:
            ev = phrase_evidence(idx, bank, event, best)
            accept, reason = decide(ev, self.min_phrase, self.colour_margin)

        cand = {"video_id": idx.video_ids[int(idx.frame_video[best])],
                "time_s": round(float(idx.frame_time[best]), 2),
                "score": round(float(sm[best]), 4)}
        ans = {"id": q["id"], "status": "FOUND", **cand} if accept else {"id": q["id"], "status": "NOT_FOUND"}
        info = {
            "id": q["id"], "decision": reason, "candidate": cand,
            "order": {"relation": relation, "context": context} if use_order else None,
            "box": [round(float(v), 4) for v in idx.region_box[int(best_row[best])]],
            "phrases": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}
                        for d in ev["items"]] if ev else None,
            "text_encoder_calls": bank.calls,
        }
        return ans, info


def run_search(index_dir: str, queries_path: str, out_path: str, device: str = "auto",
               smooth: int = DEFAULT_SMOOTH, stats_path: str | None = None,
               region_weight: float = DEFAULT_REGION_WEIGHT,
               evidence_path: str | None = None, reject: bool = True,
               min_phrase: float = DEFAULT_MIN_PHRASE,
               colour_margin: float = DEFAULT_COLOUR_MARGIN, order: bool = True,
               batch_text: bool = True) -> list[dict]:
    t0 = time.perf_counter()
    s = Searcher(index_dir, device, smooth, region_weight, reject, min_phrase, colour_margin,
                 order, batch_text)
    s.sync()
    t_load = time.perf_counter() - t0

    queries = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    answers, evidence, lat = [], [], []
    for q in queries:
        s.sync()
        t1 = time.perf_counter()
        ans, info = s.answer(q)
        s.sync()
        lat.append(time.perf_counter() - t1)
        answers.append(ans)
        evidence.append(info)

    Path(out_path).write_text(json.dumps(answers, indent=2), encoding="utf-8")
    if evidence_path:
        Path(evidence_path).write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    stats = {
        "queries": len(queries),
        "device": s.enc.device,
        "load_index_and_model_s": round(t_load, 2),
        "query_latency_ms_median": round(1000 * float(np.median(lat)), 2) if lat else None,
        "query_latency_ms_max": round(1000 * float(np.max(lat)), 2) if lat else None,
    }
    print(f"[search] {json.dumps(stats)}", flush=True)
    if stats_path:
        Path(stats_path).write_text(json.dumps(stats, indent=2))
    return answers
