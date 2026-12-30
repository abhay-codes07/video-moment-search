"""Video decoding with exact presentation timestamps (PyAV)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple

import av
from PIL import Image

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def list_videos(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    vids = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if not vids:
        raise FileNotFoundError(f"no video files found in {folder}")
    return vids


def sample_frames(path: str | Path, fps: float) -> Iterator[Tuple[float, Image.Image]]:
    """Yield (time_s, RGB image) at roughly `fps` samples per second.

    time_s is the frame's presentation timestamp relative to the start of the
    supplied file (stream start_time is subtracted), so it can be used directly
    to seek in the MP4.  We keep the first decoded frame whose timestamp reaches
    each sampling tick, so the reported time is the *actual* time of the frame
    that was embedded, not the nominal tick.
    """
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = float(stream.time_base)
        start = (stream.start_time or 0) * tb
        step = 1.0 / fps
        next_tick = 0.0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = frame.pts * tb - start
            if t + 1e-6 < next_tick:
                continue
            yield round(t, 3), frame.to_image()
            # advance past t so irregular streams never emit bursts
            while next_tick <= t + 1e-6:
                next_tick += step


def grab_frame(path: str | Path, time_s: float) -> Image.Image:
    """Return the frame displayed at `time_s` (used for contact sheets)."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        start = (stream.start_time or 0) * tb
        container.seek(int(max(time_s + start - 1.0, 0) / tb), stream=stream, backward=True)
        last = None
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            last = frame
            if frame.pts * tb - start >= time_s - 1e-3:
                break
        if last is None:
            raise RuntimeError(f"could not decode {path} at {time_s}s")
        return last.to_image()
