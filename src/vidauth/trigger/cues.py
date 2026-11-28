"""Cheap, model-free cues for 'this segment may need external evidence'.

Every cue is a number in [0, 1]. They are heuristics: tune weights and thresholds on a
dev split, and inspect the `reasons` the pipeline prints before trusting them.
"""
from __future__ import annotations

import math
import re
from typing import Optional

import numpy as np

from ..config import TriggerConfig
from ..schemas import VideoRecord

# ------------------------------------------------------------- claim density
_YEAR = re.compile(r"\b(?:1[89]\d\d|20\d\d)\b")
_MONEY = re.compile(r"[$€£¥]\s?\d|\d\s?(?:million|billion|thousand|percent|%|万|亿|元)", re.IGNORECASE)
_NUMBER = re.compile(r"\d[\d,.:]*")
_SENTENCE = re.compile(r"[.!?。！？]\s*")

_CLAIM_WORDS = {
    "said", "says", "announced", "reported", "according", "confirmed", "denied", "killed", "died",
    "arrested", "won", "lost", "record", "first", "never", "always", "breaking", "official",
    "officials", "police", "government", "president", "minister", "court", "ruled", "proved",
    "caused", "because", "shows", "revealed", "leaked", "attack", "attacked", "fired", "crashed",
}
_CLAIM_CJK = ("据", "报道", "宣布", "证实", "否认", "死亡", "逮捕", "获胜", "纪录", "官方", "警方",
              "政府", "总统", "法院", "爆料", "事故", "袭击")

_LOCATION = re.compile(r"\b[A-Z][a-zA-Z.\- ]{2,},\s*[A-Z][a-zA-Z.\- ]{2,}\b")
_DATE = re.compile(r"\b(?:\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}|\d{4}[/.\-]\d{1,2}[/.\-]\d{1,2}|"
                   r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2})\b", re.IGNORECASE)


def count_proper_nouns(text: str) -> int:
    """Capitalised Latin words that are not the first word of a sentence."""
    n = 0
    for sentence in _SENTENCE.split(text):
        words = sentence.split()
        n += sum(1 for w in words[1:] if len(w) >= 3 and w[0].isupper() and w[1:].islower())
    return n


def claim_cue(text: str) -> float:
    """How 'checkable' the text sounds: dates, numbers, money, named entities, event words."""
    if not text or len(text.strip()) < 8:
        return 0.0
    lower = text.lower()
    years = len(_YEAR.findall(text))
    money = len(_MONEY.findall(text))
    numbers = max(0, min(4, len(_NUMBER.findall(text)) - years - money))
    proper = min(6, count_proper_nouns(text))
    words = min(3, sum(1 for w in re.findall(r"[a-z]+", lower) if w in _CLAIM_WORDS))
    cjk = min(3, sum(1 for w in _CLAIM_CJK if w in text))
    raw = 1.0 * years + 1.0 * money + 0.7 * numbers + 0.5 * proper + 1.0 * words + 1.0 * cjk
    return float(1.0 - math.exp(-raw / 3.0))


def onscreen_cue(overlay_texts: list[str]) -> float:
    """Titles, scoreboards, place/date captions: informative on-screen text that is not a subtitle."""
    best = 0.0
    for t in overlay_texts:
        if _LOCATION.search(t) or _DATE.search(t) or _NUMBER.search(t):
            best = max(best, 0.9)
        elif len(t.strip()) >= 3:
            best = max(best, 0.4)
    return best


# ------------------------------------------------------ discontinuity (splice)
def robust_z(values: np.ndarray, floor: float = 0.03) -> np.ndarray:
    """Median/MAD z-score ignoring NaNs; NaN stays NaN.

    `floor` is the smallest scale used for the division (in cosine-distance units): without
    it, a video whose segments all look alike has MAD near zero and every tiny wobble
    becomes a huge z-score."""
    out = np.full_like(values, np.nan, dtype=np.float64)
    ok = ~np.isnan(values)
    if ok.sum() < 5:                       # too few points to know what 'normal' is
        return out
    med = np.median(values[ok])
    mad = np.median(np.abs(values[ok] - med))
    scale = max(1.4826 * mad, floor)
    out[ok] = (values[ok] - med) / scale
    return out


def squash(z: np.ndarray, mid: float, scale: float) -> np.ndarray:
    """Logistic map from z-score to [0, 1]; NaN -> 0."""
    with np.errstate(over="ignore", invalid="ignore"):
        out = 1.0 / (1.0 + np.exp(-(z - mid) / scale))
    return np.nan_to_num(out, nan=0.0)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def adjacent_cosine_distance(vectors: list[Optional[np.ndarray]]) -> np.ndarray:
    """d[i] = 1 - cos(v[i-1], v[i]); NaN when either vector is missing; d[0] = NaN."""
    d = np.full(len(vectors), np.nan)
    for i in range(1, len(vectors)):
        a, b = vectors[i - 1], vectors[i]
        if a is not None and b is not None:
            d[i] = 1.0 - float(np.dot(_unit(a), _unit(b)))
    return d


def segment_image_vectors(n_segments: int, emb: dict[str, np.ndarray]) -> list[Optional[np.ndarray]]:
    """Mean keyframe embedding per segment (None if the segment has no keyframes)."""
    img = emb.get("image")
    seg_idx = emb.get("image_segment_idx")
    vecs: list[Optional[np.ndarray]] = [None] * n_segments
    if img is None or seg_idx is None or len(img) == 0:
        return vecs
    buckets: dict[int, list[np.ndarray]] = {}
    for row, s in zip(img.astype(np.float32), seg_idx):
        buckets.setdefault(int(s), []).append(_unit(row))
    for s, rows in buckets.items():
        if 0 <= s < n_segments:
            vecs[s] = np.mean(rows, axis=0)
    return vecs


def segment_text_vectors(n_segments: int, emb: dict[str, np.ndarray]) -> list[Optional[np.ndarray]]:
    text, valid = emb.get("text"), emb.get("text_valid")
    vecs: list[Optional[np.ndarray]] = [None] * n_segments
    if text is None or valid is None:
        return vecs
    for i in range(min(n_segments, len(text))):
        if bool(valid[i]):
            vecs[i] = text[i].astype(np.float32)
    return vecs


def _norm(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", s).casefold()


def watermark_change(record: VideoRecord) -> np.ndarray:
    """1 - Jaccard overlap of watermark/handle text between neighbouring segments."""
    sets = [{_norm(w.text) for w in s.watermarks if _norm(w.text)} for s in record.segments]
    out = np.zeros(len(sets))
    for i in range(1, len(sets)):
        union = sets[i - 1] | sets[i]
        if union:
            out[i] = 1.0 - len(sets[i - 1] & sets[i]) / len(union)
    return out


# ------------------------------------------------------------------- combine
def compute_cues(record: VideoRecord, emb: dict[str, np.ndarray], cfg: TriggerConfig) -> list[dict[str, float]]:
    n = len(record.segments)
    vis_d = adjacent_cosine_distance(segment_image_vectors(n, emb))
    txt_d = adjacent_cosine_distance(segment_text_vectors(n, emb))
    vis = squash(robust_z(vis_d), cfg.disc_z_mid, cfg.disc_z_scale)
    txt = squash(robust_z(txt_d), cfg.disc_z_mid, cfg.disc_z_scale)
    vis = np.where(np.nan_to_num(vis_d, nan=0.0) >= cfg.visual_min_dist, vis, 0.0)
    txt = np.where(np.nan_to_num(txt_d, nan=0.0) >= cfg.topic_min_dist, txt, 0.0)
    wm = watermark_change(record)

    cues = []
    for i, seg in enumerate(record.segments):
        spoken_and_read = " ".join([seg.asr_text] + [o.text for o in seg.ocr])
        overlays = [o.text for o in seg.ocr if o.tag == "overlay"]
        cues.append({
            "claim": round(claim_cue(spoken_and_read), 3),
            "onscreen": round(onscreen_cue(overlays), 3),
            "visual_discontinuity": round(float(vis[i]), 3),
            "topic_shift": round(float(txt[i]), 3),
            "watermark_change": round(float(wm[i]), 3),
        })
    return cues


def noisy_or(cues: dict[str, float], weights: dict[str, float]) -> float:
    """1 - prod(1 - w_i * c_i): any strong cue is enough, several weak ones add up."""
    p = 1.0
    for name, value in cues.items():
        p *= 1.0 - min(1.0, max(0.0, weights.get(name, 0.0) * value))
    return round(1.0 - p, 4)


def check_types_from_cues(cues: dict[str, float], overlay_texts: list[str]) -> list[str]:
    types = []
    if cues.get("claim", 0) >= 0.5 or cues.get("onscreen", 0) >= 0.5:
        types.append("claim")
    if any(_LOCATION.search(t) or _DATE.search(t) for t in overlay_texts):
        types.append("context")
    if max(cues.get("visual_discontinuity", 0), cues.get("watermark_change", 0),
           cues.get("topic_shift", 0)) >= 0.5:
        types.append("provenance")
    return types