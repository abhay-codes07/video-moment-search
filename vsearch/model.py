"""Thin wrapper around a dual-encoder image/text model (SigLIP / CLIP family).

Any Hugging Face checkpoint that exposes get_image_features / get_text_features
works; the checkpoint id is stored in the index so search always uses the same
weights that built it.
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np
import torch
from PIL import Image

DEFAULT_MODEL = "google/siglip2-base-patch16-384"

_LEAD = re.compile(
    r"^\s*(please\s+)?(find|show|locate|retrieve|search for|look for|give me|get)\s+(me\s+)?",
    re.IGNORECASE,
)


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def clean_query(text: str) -> str:
    """Turn an instruction ("Find someone riding ...") into a caption.

    The encoders were trained on image captions, not commands, so the leading
    imperative verb is noise.  Purely syntactic; no query-specific rules.
    """
    t = _LEAD.sub("", text.strip()).strip().rstrip(".").strip()
    return t or text.strip()


_ORDER = re.compile(r"[,;]?\s+\b(after|before|once)\b\s+", re.IGNORECASE)
_LEADING = re.compile(r"^\s*(after|before|once)\b\s+(.+?),\s+(.+)$", re.IGNORECASE)


def split_temporal(text: str) -> tuple[str, str | None, str | None]:
    """Split an ordered request into (event, relation, context).

        "<event> after/before/once <context>"   ->  (event, relation, context)
        "After/Before/Once <context>, <event>"  ->  (event, relation, context)

    A single frame cannot show "after the bus is gone"; a dual encoder treats
    the clause as a bag of nouns and is pulled toward frames that *contain* the
    bus.  The requested event is scored on its own, and the context is used
    only to decide which part of the video is eligible (see search.order_mask).
    "once" is treated as "after".  Returns (text, None, None) when there is no
    ordering word.
    """
    m = _LEADING.match(text)
    if m and len(m.group(2).split()) >= 2 and len(m.group(3).split()) >= 2:
        return clean_query(m.group(3)), _rel(m.group(1)), m.group(2).strip().rstrip(".")
    m = _ORDER.search(text)
    if not m or m.start() < 8:      # ordering word at the very start without a comma: leave alone
        return text, None, None
    main, ctx = text[: m.start()].strip(), text[m.end():].strip().rstrip(".")
    if len(main.split()) < 2 or not ctx:
        return text, None, None
    return main, _rel(m.group(1)), ctx


def _rel(word: str) -> str:
    return "before" if word.lower() == "before" else "after"


class Encoder:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str = "auto"):
        from transformers import AutoModel, AutoProcessor

        self.model_id = model_id
        self.device = pick_device(device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).eval().to(self.device)
        self.is_siglip = "siglip" in model_id.lower()
        self.half = self.device == "cuda"
        if self.half:
            self.model.half()

    @staticmethod
    def _tensor(out) -> torch.Tensor:
        return out if isinstance(out, torch.Tensor) else out.pooler_output

    @torch.inference_mode()
    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        px = self.processor(images=list(images), return_tensors="pt")["pixel_values"].to(self.device)
        if self.half:
            px = px.half()
        feats = self._tensor(self.model.get_image_features(pixel_values=px)).float()
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.cpu().numpy()

    @torch.inference_mode()
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if self.is_siglip:
            # SigLIP was trained with lower-cased text padded to 64 tokens.
            texts = [t.lower() for t in texts]
            tok = self.processor(text=texts, padding="max_length", max_length=64,
                                 truncation=True, return_tensors="pt")
        else:
            tok = self.processor(text=texts, padding=True, truncation=True, return_tensors="pt")
        tok = {k: v.to(self.device) for k, v in tok.items() if k in ("input_ids", "attention_mask")}
        feats = self._tensor(self.model.get_text_features(**tok)).float()
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.cpu().numpy()
