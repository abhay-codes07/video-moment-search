"""Evidence checks used to reject queries with no real match.

The full-sentence score is dominated by scene words: "a person in the
locker-lined hallway wearing a bright yellow motorcycle helmet" scores high on
any hallway frame.  After the best frame is chosen, the request is cut into
short phrases and each phrase is checked against the regions of the frames
around that moment:

1. Weakest phrase.  Every phrase must reach a minimum similarity somewhere
   nearby.  Catches requests whose key object is clearly absent.
2. Colour swap.  For a phrase that names a colour, the same phrase is scored
   with every other basic colour on the region where it matched best.  If a
   different colour fits clearly better, the detail is wrong (a white bus is
   not "a bright yellow school bus").

Both thresholds were set on calibration queries only; see NOTES.md.
"""
from __future__ import annotations

import re

import numpy as np

DEFAULT_MIN_PHRASE = 0.055
DEFAULT_COLOUR_MARGIN = -0.021

# multi-word prepositions first so they are removed as a unit
_MULTI = re.compile(r"\b(next to|in front of|to the left of|to the right of|on top of|close to)\b", re.I)
_SPLIT = re.compile(
    r"\s*(?:,|;|\b(?:on|in|at|of|to|with|near|beside|behind|between|across|through|past|toward|"
    r"towards|from|over|under|by|as|and|wearing|holding|carrying|inside|outside|along|around|"
    r"against|onto|into|above|below)\b)\s*", re.I)
_DET = re.compile(r"^(a|an|the|some|several|one|two|three)\s+", re.I)
# Words that name a position or a generic agent rather than something to look for.
_VAGUE = {"edge", "foreground", "background", "side", "left", "right", "front", "back", "middle",
          "centre", "center", "top", "bottom", "corner", "area", "scene", "view", "frame", "rows",
          "row", "block", "entire", "whole", "someone", "somebody", "person", "people", "something",
          # words about being seen rather than about what is seen
          "visible", "seen", "shown", "showing", "located", "present", "there", "here", "same"}
_OR = re.compile(r"\b([\w\-]+)\s+or\s+([\w\-]+)\b", re.I)

COLOURS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white",
           "gray", "silver"]
_COLOUR = re.compile(r"\b((?:bright|dark|light|pale|deep)\s+)?(" + "|".join(COLOURS + ["grey"]) + r")\b", re.I)


def phrases(text: str) -> list[str]:
    """Cut a caption into short checkable phrases; drop purely positional ones."""
    parts = [p.strip() for p in _SPLIT.split(_MULTI.sub(",", text)) if p and p.strip()]
    keep = []
    for p in parts:
        words = re.findall(r"[a-zA-Z][a-zA-Z\-]*", _DET.sub("", p).lower())
        if not words or all(w in _VAGUE for w in words):
            continue
        keep.append(p)
    return keep or [text]


def variants(phrase: str) -> list[str]:
    """"a pink or red bench" -> ["a pink bench", "a red bench"]; either one satisfies it."""
    m = _OR.search(phrase)
    if not m:
        return [phrase]
    return [phrase[: m.start()] + m.group(1) + phrase[m.end():],
            phrase[: m.start()] + m.group(2) + phrase[m.end():]]


def colour_swaps(phrase: str) -> list[str]:
    """The phrase with its first colour word replaced by each other basic colour."""
    m = _COLOUR.search(phrase)
    if not m:
        return []
    stated = m.group(2).lower().replace("grey", "gray")
    return [phrase[: m.start()] + c + phrase[m.end():] for c in COLOURS if c != stated]


def texts_needed(text: str) -> list[str]:
    """Every string evidence() will ask for, so they can be encoded in one batch."""
    out = []
    for p in phrases(text):
        for v in variants(p):
            out.append(v)
            out.extend(colour_swaps(v))
    return out


def evidence(idx, encode, text: str, frame: int, window_s: float = 2.0) -> dict:
    """Phrase scores and colour margins around `frame` (cosine similarity scale).

    `encode` maps a list of strings to unit vectors (an Encoder.encode_texts or
    a search.TextBank).
    """
    near = np.flatnonzero((idx.frame_video == idx.frame_video[frame]) &
                          (np.abs(idx.frame_time - idx.frame_time[frame]) <= window_s))
    emb = idx.emb[np.flatnonzero(np.isin(idx.region_frame, near))]

    items = []            # one entry per phrase: best variant
    for p in phrases(text):
        best = None
        for v in variants(p):
            swaps = colour_swaps(v)
            s = emb @ encode([v] + swaps).T                        # (regions, 1 + swaps)
            r = int(s[:, 0].argmax())
            score = float(s[r, 0])
            margin = float(score - s[r, 1:].max()) if swaps else None
            cand = {"phrase": v, "score": score, "colour_margin": margin}
            # a variant is better if it passes the colour test more comfortably, then by score
            key = (margin if margin is not None else 0.0, score)
            if best is None or key > best[0]:
                best = (key, cand)
        items.append(best[1])
    weakest = min(items, key=lambda d: d["score"])
    margins = [d for d in items if d["colour_margin"] is not None]
    worst_colour = min(margins, key=lambda d: d["colour_margin"]) if margins else None
    return {"items": items, "min_phrase": weakest["score"], "weakest": weakest["phrase"],
            "colour_margin": worst_colour["colour_margin"] if worst_colour else None,
            "colour_phrase": worst_colour["phrase"] if worst_colour else None}


def decide(ev: dict, min_phrase: float = DEFAULT_MIN_PHRASE,
           colour_margin: float = DEFAULT_COLOUR_MARGIN) -> tuple[bool, str]:
    """(accept, reason)."""
    if ev["min_phrase"] < min_phrase:
        return False, f'weak phrase "{ev["weakest"]}" {ev["min_phrase"]:.3f} < {min_phrase}'
    if ev["colour_margin"] is not None and ev["colour_margin"] < colour_margin:
        return False, f'another colour fits "{ev["colour_phrase"]}" better ({ev["colour_margin"]:+.3f})'
    return True, "ok"
