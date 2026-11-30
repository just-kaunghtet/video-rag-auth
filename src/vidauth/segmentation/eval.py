"""Evaluation helpers for segmentation (use on the annotated subset, dev split first)."""
from __future__ import annotations


def boundary_f1(pred: list[float], gold: list[float], tol_s: float = 1.0) -> dict[str, float]:
    """One-to-one greedy matching of boundaries within +-tol_s (closest pairs first)."""
    pairs = sorted((abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)
                   if abs(p - g) <= tol_s)
    used_p, used_g, tp = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            tp += 1
    precision = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    recall = tp / len(gold) if gold else (1.0 if not pred else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp}


def span_containment(segments: list[tuple[float, float]], gold_spans: list[tuple[float, float]],
                     slack_s: float = 0.5) -> float:
    """Fraction of annotated spans that fit inside ONE segment (within slack).
    Low values mean annotated claims are being cut across segments."""
    if not gold_spans:
        return 1.0
    hit = sum(any(s - slack_s <= g0 and g1 <= e + slack_s for s, e in segments) for g0, g1 in gold_spans)
    return hit / len(gold_spans)