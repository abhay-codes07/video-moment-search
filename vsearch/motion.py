"""Motion-guided subject crops for fixed-camera footage.

A distant person is ~20 px tall once a 1080p frame is shrunk to the encoder
input, so the full-frame embedding barely sees them.  With a fixed camera the
things worth zooming into are the things that differ from the per-video median
background: people, vehicles, objects being moved.  We crop around those blobs
and embed the crops as extra regions.  No detector and no extra model.

Limit: anything that stays still for most of the clip becomes background and
gets no crop (it is still covered by the full frame).
"""
from __future__ import annotations

import numpy as np

SMALL = (480, 270)          # (w, h) used for the background model
PADS = (1.6, 3.2)           # tight crop for attributes, wide crop for context


BG_STRIDE = 4               # every 4th sampled frame feeds the background
BG_MAX = 240                # hard cap on stored background frames (about 93 MB)


class BackgroundBuilder:
    """Collects a bounded, evenly spaced subset of low-res frames for the median.

    Memory stays below BG_MAX frames however long the video is: when the cap is
    reached every other stored frame is dropped and the stride doubles.
    """

    def __init__(self):
        self.frames, self.stride, self.n = [], BG_STRIDE, 0

    def add(self, small: np.ndarray) -> None:
        if self.n % self.stride == 0:
            self.frames.append(small)
            if len(self.frames) > BG_MAX:
                self.frames = self.frames[::2]
                self.stride *= 2
        self.n += 1

    def result(self) -> np.ndarray | None:
        if not self.frames:
            return None
        return np.median(np.stack(self.frames), axis=0).astype(np.uint8)


def motion_boxes(small: np.ndarray, bg: np.ndarray, thr: int = 28,
                 min_frac: float = 0.0012, max_boxes: int = 4) -> list[tuple[float, float, float, float]]:
    """Normalised boxes of the largest blobs that differ from the background."""
    import cv2

    a = cv2.GaussianBlur(small, (5, 5), 0).astype(np.int16)
    b = cv2.GaussianBlur(bg, (5, 5), 0).astype(np.int16)
    mask = (np.abs(a - b).max(axis=2) > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    H, W = mask.shape
    blobs = []
    for x, y, w, h, area in stats[1:]:
        if area < min_frac * H * W:
            continue
        blobs.append((int(area), x / W, y / H, (x + w) / W, (y + h) / H))
    blobs.sort(reverse=True)
    return [bl[1:] for bl in blobs[:max_boxes]]


def expand(box, pad: float, aspect: float, min_h: float = 0.22):
    """Grow a blob box into a pixel-square crop (normalised coords, clamped)."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    h = min(max((y1 - y0) * pad, (x1 - x0) * pad, min_h), 1.0)
    w = min(h / aspect, 1.0)
    x0 = min(max(cx - w / 2, 0.0), 1.0 - w)
    y0 = min(max(cy - h / 2, 0.0), 1.0 - h)
    return (x0, y0, x0 + w, y0 + h)


def subject_boxes(small: np.ndarray, bg: np.ndarray, aspect: float,
                  max_boxes: int = 4, pads: tuple = PADS) -> list[tuple]:
    return [expand(b, p, aspect) for b in motion_boxes(small, bg, max_boxes=max_boxes) for p in pads]
