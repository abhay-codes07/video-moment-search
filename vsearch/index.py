"""Build and load the on-disk frame index."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from .model import DEFAULT_MODEL, Encoder
from .video import list_videos, sample_frames

INDEX_VERSION = 1


def build_index(videos_dir: str, out_dir: str, model_id: str = DEFAULT_MODEL,
                fps: float = 2.0, batch_size: int = 16, device: str = "auto") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    enc = Encoder(model_id, device)
    t_model = time.perf_counter() - t0

    embs: list[np.ndarray] = []
    video_ids: list[str] = []
    frame_video: list[int] = []
    frame_time: list[float] = []
    per_video = {}

    t1 = time.perf_counter()
    for vi, path in enumerate(list_videos(videos_dir)):
        vid = path.stem  # files are named by video ID
        video_ids.append(vid)
        n0 = len(frame_time)
        batch, times = [], []

        def flush():
            if batch:
                embs.append(enc.encode_images(batch))
                frame_time.extend(times)
                frame_video.extend([vi] * len(times))
                batch.clear()
                times.clear()

        for t, img in sample_frames(path, fps):
            batch.append(img)
            times.append(t)
            if len(batch) >= batch_size:
                flush()
        flush()
        per_video[vid] = {"frames": len(frame_time) - n0,
                          "last_time_s": frame_time[-1] if len(frame_time) > n0 else None}
        print(f"[index] {vid}: {per_video[vid]['frames']} frames", flush=True)
    t_index = time.perf_counter() - t1

    emb = np.concatenate(embs).astype(np.float16)  # unit vectors; fp16 halves the file
    np.save(out / "embeddings.npy", emb)
    np.save(out / "frame_video.npy", np.asarray(frame_video, dtype=np.int32))
    np.save(out / "frame_time.npy", np.asarray(frame_time, dtype=np.float32))

    size = sum(p.stat().st_size for p in out.glob("*.npy"))
    meta = {
        "index_version": INDEX_VERSION,
        "model_id": model_id,
        "device": enc.device,
        "sample_fps": fps,
        "video_ids": video_ids,
        "per_video": per_video,
        "frames_processed": int(emb.shape[0]),
        "embedding_dim": int(emb.shape[1]),
        "embedding_dtype": "float16",
        "index_bytes": int(size),
        "model_load_s": round(t_model, 2),
        "indexing_s": round(t_index, 2),
        "frames_per_s": round(emb.shape[0] / max(t_index, 1e-9), 2),
        "platform": platform.platform(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[index] {meta['frames_processed']} frames, {size/1e6:.2f} MB, "
          f"{t_index:.1f}s on {enc.device} -> {out}", flush=True)
    return meta


class Index:
    def __init__(self, index_dir: str):
        d = Path(index_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        self.emb = np.load(d / "embeddings.npy").astype(np.float32)
        self.frame_video = np.load(d / "frame_video.npy")
        self.frame_time = np.load(d / "frame_time.npy")
        self.video_ids = self.meta["video_ids"]
        self.fps = float(self.meta["sample_fps"])
