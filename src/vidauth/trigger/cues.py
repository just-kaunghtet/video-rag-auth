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
    "arrested", "won", "lost", "breaking", "police", "government", "president", "minister", "court",
    "ruled", "revealed", "leaked", "attack", "attacked", "fired", "crashed",
}
_CLAIM_CJK = ("据", "报道", "宣布", "证实", "否认", "死亡", "逮捕", "获胜", "纪录", "官方", "警方",
              "政府", "总统", "法院", "爆料", "事故", "袭击")

_LOCATION = re.compile(r"\b[A-Z][a-zA-Z.\- ]{2,},\s*[A-Z][a-zA-Z.\- ]{2,}\b")
_DATE = re.compile(r"\b(?:\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}|\d{4}[/.\-]\d{1,2}[/.\-]\d{1,2}|"
                   r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2})\b", re.IGNORECASE)

def _looks_like_context(text: str) -> bool:
    """A date, or a short 'Place, Place' label. Long text with a comma is not a location."""
    t = text.strip()
    return bool(_DATE.search(t)) or bool(_LOCATION.search(t) and len(t) <= 40 and len(t.split()) <= 4)

def count_proper_nouns(text: str) -> int:
    """Capitalised Latin words that are not the first word of a sentence."""
    n = 0
    for sentence in _SENTENCE.split(text):
        words = sentence.split()
        n += sum(1 for w in words[1:] if len(w) >= 3 and w[0].isupper() and w[1:].islower())
    return n

def claim_cue(text: str) -> float:
    """How 'checkable' the text sounds: dates, numbers, money, named entities, event words.
    Evidence in text longer than 160 characters is scaled down, so long speech does not score
    high just for being long."""
    if not text or len(text.strip()) < 8:
        return 0.0
    lower = text.lower()
    years = len(_YEAR.findall(text))
    money = len(_MONEY.findall(text))
    numbers = max(0, min(4, len(_NUMBER.findall(text)) - years - money))
    proper = min(8, count_proper_nouns(text))
    words = min(3, sum(1 for w in re.findall(r"[a-z]+", lower) if w in _CLAIM_WORDS))
    cjk = min(3, sum(1 for w in _CLAIM_CJK if w in text))
    raw = 1.0 * years + 1.0 * money + 0.5 * numbers + 0.25 * proper + 1.0 * words + 1.0 * cjk
    raw *= 160.0 / max(160.0, float(len(text)))
    return float(1.0 - math.exp(-raw / 3.0))


def onscreen_cue(overlay_texts: list[str]) -> float:
    """Informative on-screen text that is not a subtitle: dates score high, short place-like
    labels medium, plain numbers and other text low."""
    best = 0.0
    for t in overlay_texts:
        t = t.strip()
        if len(t) < 3:
            continue
        if t.casefold() in {"subscribe", "follow", "like", "share"}:
            best = max(best, 0.4)
            continue
        if _DATE.search(t):
            best = max(best, 0.9)
        elif _looks_like_context(t):
            best = max(best, 0.9)
        elif _NUMBER.search(t):
            best = max(best, 0.3)
        else:
            best = max(best, 0.15)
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

PROVENANCE_CUES = ("visual_discontinuity", "topic_shift", "watermark_change")

def provenance_strength(cues: dict[str, float]) -> float:
    """Strongest structural (source-change) evidence for a segment."""
    return max(cues.get(c, 0.0) for c in PROVENANCE_CUES)


def relative_cue(raw: np.ndarray, cfg: TriggerConfig) -> np.ndarray:
    """Judge a cue against the video's own typical level (median/MAD), like the discontinuity cues.
    Segments below `rel_min_raw` stay at 0. Videos with fewer than 5 segments keep the raw value."""
    z = robust_z(raw, floor=0.1)
    if np.isnan(z).all():
        return raw
    out = squash(z, cfg.rel_z_mid, cfg.rel_z_scale)
    return np.where(raw >= cfg.rel_min_raw, out, 0.0)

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
    claim_raw = np.array([claim_cue(" ".join([s.asr_text] + [o.text for o in s.ocr])) for s in record.segments])
    onscreen_raw = np.array([onscreen_cue([o.text for o in s.ocr if o.tag == "overlay"])
                             for s in record.segments])
    if cfg.relative_cues:
        claim_v, onscreen_v = relative_cue(claim_raw, cfg), relative_cue(onscreen_raw, cfg)
    else:
        claim_v, onscreen_v = claim_raw, onscreen_raw

    cues = []
    for i in range(n):
        cues.append({
            "claim": round(float(claim_v[i]), 3),
            "onscreen": round(float(onscreen_v[i]), 3),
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
    if any(_looks_like_context(t) for t in overlay_texts):
        types.append("context")
    if provenance_strength(cues) >= 0.5:
        types.append("provenance")
    return types
