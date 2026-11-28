"""Evaluate the trigger against annotated spans (dev split first).

Gold format: {video_id: [[start_s, end_s], ...]} = time spans where evidence is needed
(for EVID-Bench: spans of the manipulated parts, annotated by you or aligned from the
ground-truth forgery points).
"""
from __future__ import annotations

from ..schemas import SegmentResult, TriggerResult


def gold_segment_ids(segments: SegmentResult, spans: list[list[float]], min_overlap_s: float = 0.5) -> set[str]:
    out = set()
    for seg in segments.segments:
        for a, b in spans:
            if min(seg.end, b) - max(seg.start, a) >= min(min_overlap_s, (b - a) / 2):
                out.add(seg.segment_id)
                break
    return out


def trigger_metrics(pred: set[str], gold: set[str], n_segments: int) -> dict[str, float]:
    tp = len(pred & gold)
    precision = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    recall = tp / len(gold) if gold else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "trigger_rate": len(pred) / n_segments if n_segments else 0.0}


def recall_at_k(result: TriggerResult, gold: set[str], ks=(3, 5, 10)) -> dict[int, float]:
    """Fraction of gold segments found among the k highest-scoring segments."""
    if not gold:
        return {k: 1.0 for k in ks}
    ranked = [s.segment_id for s in sorted(result.segments, key=lambda s: s.rank)]
    return {k: len(set(ranked[:k]) & gold) / len(gold) for k in ks}


def sweep_thresholds(results: dict[str, TriggerResult], gold: dict[str, set[str]],
                     thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7)) -> list[dict]:
    """Micro-averaged precision/recall over all videos for several thresholds
    (ignores the per-video budget so you see the raw score quality)."""
    rows = []
    for t in thresholds:
        tp = fp = fn = n = 0
        for vid, res in results.items():
            pred = {s.segment_id for s in res.segments if s.score >= t}
            g = gold.get(vid, set())
            tp += len(pred & g)
            fp += len(pred - g)
            fn += len(g - pred)
            n += len(res.segments)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"threshold": t, "precision": round(p, 3), "recall": round(r, 3),
                     "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
                     "trigger_rate": round((tp + fp) / n, 3) if n else 0.0})
    return rows