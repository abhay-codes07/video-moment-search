"""Build and load the on-disk index.

Row layout of embeddings.npy: one row per *region*.  Every sampled frame has a
full-frame region; it may also have motion-guided subject crops (default) and
grid tiles (optional, off by default: they cost 7x and did not help, see
NOTES.md).  region_frame.npy maps each row to its frame, region_box.npy holds
the normalised crop box.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from .model import DEFAULT_MODEL, Encoder
from .video import list_videos, sample_frames

INDEX_VERSION = 3
DEFAULT_TILES = "none"
FULL = (0.0, 0.0, 1.0, 1.0)


def parse_tiles(spec: str) -> list[tuple[int, int]]:
    """"3x2,5x3" -> [(3, 2), (5, 3)] as (cols, rows); "none" -> []."""
    if not spec or spec.lower() in ("none", "0", "off"):
        return []
    return [tuple(int(v) for v in part.lower().split("x")) for part in spec.split(",")]


def tile_boxes(grids: list[tuple[int, int]], overlap: float = 0.25) -> list[tuple]:
    """Normalised (x0, y0, x1, y1) boxes of overlapping grid tiles."""
    boxes = []
    for cols, rows in grids:
        w = 1.0 / (cols - (cols - 1) * overlap)
        h = 1.0 / (rows - (rows - 1) * overlap)
        for r in range(rows):
            for c in range(cols):
                x0 = (1.0 - w) * c / (cols - 1) if cols > 1 else 0.0
                y0 = (1.0 - h) * r / (rows - 1) if rows > 1 else 0.0
                boxes.append((round(x0, 4), round(y0, 4), round(x0 + w, 4), round(y0 + h, 4)))
    return boxes


def crop(img, box):
    W, H = img.size
    x0, y0, x1, y1 = box
    return img.crop((int(x0 * W), int(y0 * H), int(round(x1 * W)), int(round(y1 * H))))


# Crop budget per frame as (max blobs, zoom levels).  A CPU encodes roughly two
# images per second, so the default there is a quarter of the GPU budget.
CROP_PROFILES = {"full": (4, (1.6, 3.2)), "light": (2, (1.6,)), "none": (0, ())}


def build_index(videos_dir: str, out_dir: str, model_id: str = DEFAULT_MODEL,
                fps: float = 2.0, batch_size: int = 32, device: str = "auto",
                tiles: str = DEFAULT_TILES, motion: bool = True, crops: str = "auto") -> dict:
    from . import motion as mo

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    enc = Encoder(model_id, device)
    t_model = time.perf_counter() - t0
    grid = tile_boxes(parse_tiles(tiles))
    if crops == "auto":
        crops = "full" if enc.device in ("cuda", "mps") else "light"
    if not motion:
        crops = "none"
    max_blobs, pads = CROP_PROFILES[crops]
    motion = max_blobs > 0

    embs: list[np.ndarray] = []
    video_ids: list[str] = []
    frame_video: list[int] = []
    frame_time: list[float] = []
    region_frame: list[int] = []
    region_box: list[tuple] = []
    per_video = {}
    pending: list = []

    def flush(force: bool = False):
        while len(pending) >= batch_size or (force and pending):
            chunk = pending[:batch_size]
            del pending[:batch_size]
            embs.append(enc.encode_images(chunk))

    def add(img, box, frame_idx):
        pending.append(img if box == FULL else crop(img, box))
        region_frame.append(frame_idx)
        region_box.append(box)

    t1 = time.perf_counter()
    t_bg = 0.0
    skipped = []
    for path in list_videos(videos_dir):
        vid = path.stem  # files are named by video ID
        n0, r0 = len(frame_time), len(region_frame)
        vi = len(video_ids)
        try:
            bg = None
            if motion:
                # Pass 1: a bounded set of 480x270 copies for the background
                # median, so a clip never sits in memory at full size.
                tb = time.perf_counter()
                builder = mo.BackgroundBuilder()
                for _, img in sample_frames(path, fps):
                    builder.add(np.asarray(img.resize(mo.SMALL)))
                bg = builder.result()
                t_bg += time.perf_counter() - tb

            for t, img in sample_frames(path, fps):
                f = len(frame_time)
                frame_time.append(t)
                frame_video.append(vi)
                add(img, FULL, f)
                for box in grid:
                    add(img, box, f)
                if bg is not None:
                    small = np.asarray(img.resize(mo.SMALL))
                    for box in mo.subject_boxes(small, bg, img.size[0] / img.size[1], max_blobs, pads):
                        add(img, box, f)
                flush()
        except Exception as e:  # one unreadable file must not lose the whole collection
            print(f"[index] WARNING {path.name}: {type(e).__name__}: {e}", flush=True)
        if len(frame_time) == n0:
            skipped.append(path.name)
            print(f"[index] WARNING {path.name}: no frames decoded, skipped", flush=True)
            continue
        video_ids.append(vid)
        per_video[vid] = {"frames": len(frame_time) - n0, "regions": len(region_frame) - r0,
                          "last_time_s": frame_time[-1]}
        print(f"[index] {vid}: {per_video[vid]['frames']} frames, {per_video[vid]['regions']} regions", flush=True)
    if not frame_time:
        raise RuntimeError(f"no frames could be decoded from {videos_dir}")
    flush(force=True)
    t_index = time.perf_counter() - t1

    emb = np.concatenate(embs).astype(np.float16)  # unit vectors; fp16 halves the file
    assert emb.shape[0] == len(region_frame)
    np.save(out / "embeddings.npy", emb)
    np.save(out / "region_frame.npy", np.asarray(region_frame, dtype=np.int32))
    np.save(out / "region_box.npy", np.asarray(region_box, dtype=np.float16))
    np.save(out / "frame_video.npy", np.asarray(frame_video, dtype=np.int32))
    np.save(out / "frame_time.npy", np.asarray(frame_time, dtype=np.float32))

    size = sum(p.stat().st_size for p in out.glob("*.npy"))
    meta = {
        "index_version": INDEX_VERSION,
        "model_id": model_id,
        "device": enc.device,
        "sample_fps": fps,
        "tiles": tiles,
        "motion_crops": bool(motion),
        "crop_profile": crops,
        "skipped_files": skipped,
        "video_ids": video_ids,
        "per_video": per_video,
        "frames_processed": len(frame_time),
        "images_encoded": int(emb.shape[0]),
        "embedding_dim": int(emb.shape[1]),
        "embedding_dtype": "float16",
        "index_bytes": int(size),
        "model_load_s": round(t_model, 2),
        "indexing_s": round(t_index, 2),
        "background_pass_s": round(t_bg, 2),
        "frames_per_s": round(len(frame_time) / max(t_index, 1e-9), 2),
        "platform": platform.platform(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[index] {len(frame_time)} frames, {emb.shape[0]} images, {size/1e6:.2f} MB, "
          f"{t_index:.1f}s on {enc.device} -> {out}", flush=True)
    return meta


class Index:
    def __init__(self, index_dir: str):
        d = Path(index_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        self.frame_video = np.load(d / "frame_video.npy")
        self.frame_time = np.load(d / "frame_time.npy")
        self.video_ids = self.meta["video_ids"]
        self.fps = float(self.meta["sample_fps"])
        self.emb = np.load(d / "embeddings.npy").astype(np.float32)          # (R, D)
        F = len(self.frame_time)
        if (d / "region_frame.npy").exists():
            self.region_frame = np.load(d / "region_frame.npy")
            self.region_box = np.load(d / "region_box.npy").astype(np.float32)
        else:                                   # Checkpoint 1 index: one row per frame
            self.region_frame = np.arange(F, dtype=np.int32)
            self.region_box = np.tile(np.asarray(FULL, dtype=np.float32), (F, 1))
        # the full-frame row of every frame, in frame order
        is_full = (self.region_box == np.asarray(FULL, dtype=np.float32)).all(axis=1)
        self.full_row = np.full(F, -1, dtype=np.int64)
        rows = np.flatnonzero(is_full)
        self.full_row[self.region_frame[rows]] = rows
        assert (self.full_row >= 0).all(), "every frame needs a full-frame region"
