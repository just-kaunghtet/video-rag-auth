"""Combine cues + LLM judgment into per-segment trigger decisions for one video."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..captions.ollama_client import OllamaClient
from ..config import TriggerConfig
from ..schemas import CHECK_TYPES, SegmentTrigger, TriggerResult, VideoRecord
from .cues import check_types_from_cues, compute_cues, noisy_or, provenance_strength
from .llm import judge_segment, llm_probability


def _has_content(record: VideoRecord, i: int) -> bool:
    return bool(record.segments[i].text_for_retrieval.strip())


def _wants_llm(record: VideoRecord, i: int, heuristic: float, cfg: TriggerConfig) -> bool:
    if cfg.llm_mode == "none":
        return False
    if cfg.llm_mode == "all":
        return True
    # candidates: skip segments that are both uninformative and unsuspicious
    return heuristic >= cfg.llm_min_heuristic and (_has_content(record, i) or heuristic >= 0.5)


def fuse(heuristic: float, llm_p: Optional[float], alpha: float) -> float:
    if llm_p is None:
        return round(heuristic, 4)
    return round(alpha * heuristic + (1.0 - alpha) * llm_p, 4)


def _reasons(cues: dict[str, float], boundary: str) -> list[str]:
    out = [f"{k}={v:.2f}" for k, v in cues.items() if v >= 0.5]
    if out and boundary in ("cut", "cut+speech"):
        out.append("hard cut")
    return out


def trigger_budget(n_segments: int, cfg: TriggerConfig) -> int:
    """Per-video cap: at most max_triggers, and at most max_trigger_fraction of the segments."""
    return max(cfg.min_triggers, min(cfg.max_triggers, math.ceil(cfg.max_trigger_fraction * n_segments)))


def _llm_candidates(record: VideoRecord, heuristics: list[float], cfg: TriggerConfig) -> set[int]:
    """Segments sent to the model: those passing the prefilter, highest heuristic first, capped per video."""
    if cfg.llm_mode == "none":
        return set()
    idx = list(range(len(record.segments)))
    if cfg.llm_mode == "candidates":
        idx = [i for i in idx if _wants_llm(record, i, heuristics[i], cfg)]
    idx.sort(key=lambda i: -heuristics[i])
    if cfg.llm_max_per_video > 0:
        idx = idx[: cfg.llm_max_per_video]
    return set(idx)


def run_trigger(record: VideoRecord, emb: dict[str, np.ndarray], client: Optional[OllamaClient],
                cfg: TriggerConfig) -> TriggerResult:
    cues_all = compute_cues(record, emb, cfg)
    heuristics = [noisy_or(c, cfg.weights) for c in cues_all]
    judged = _llm_candidates(record, heuristics, cfg) if client is not None else set()
    rows: list[SegmentTrigger] = []

    for i, seg in enumerate(record.segments):
        cues, h = cues_all[i], heuristics[i]
        llm, err, p = None, None, None
        if i in judged:
            llm, err = judge_segment(client, record, i, cues, cfg)
            p = llm_probability(llm) if llm else None

        overlays = [o.text for o in seg.ocr if o.tag == "overlay"]
        types = check_types_from_cues(cues, overlays)
        if llm:
            types = list(dict.fromkeys(types + llm.check_types))
        rows.append(SegmentTrigger(
            segment_id=seg.segment_id, idx=seg.idx, start=seg.start, end=seg.end, cues=cues,
            heuristic_score=h, llm=llm, llm_error=err, score=fuse(h, p, cfg.alpha), rank=0, triggered=False,
            check_types=[t for t in types if t in CHECK_TYPES],
            statements=llm.statements if llm else [], reasons=_reasons(cues, seg.boundary_start)))

    n = len(rows)
    order = sorted(range(n), key=lambda i: (-rows[i].score, rows[i].idx))
    for rank, i in enumerate(order, start=1):
        rows[i].rank = rank

    budget = trigger_budget(n, cfg)
    # 1. reserve a few slots for structural evidence (discontinuity / source change), which
    #    text-heavy segments would otherwise crowd out
    reserved = sorted(
        (i for i in range(n)
         if provenance_strength(rows[i].cues) >= 0.5 and rows[i].score >= cfg.provenance_min_score),
        key=lambda i: (-provenance_strength(rows[i].cues), -rows[i].score))[: min(cfg.provenance_slots, budget)]
    chosen = set(reserved)
    # 2. fill the rest by overall score, above the threshold, within the budget
    for i in order:
        if len(chosen) >= budget:
            break
        if rows[i].score >= cfg.threshold:
            chosen.add(i)
    # 3. optional minimum so a video is never left with nothing to check
    chosen.update(order[: cfg.min_triggers])

    reserved_set = set(reserved)
    for i in range(n):
        rows[i].triggered = i in chosen
        if i in reserved_set:
            rows[i].reasons.append("reserved provenance slot")
        if rows[i].triggered and not rows[i].check_types:
            rows[i].check_types = ["claim"]        # triggered with no specific reason: default to a claim check
    return TriggerResult(video_id=record.video_id, segments=rows)


def format_triggers(result: TriggerResult, record: VideoRecord, top: int = 15) -> str:
    """Human-readable table of the top-ranked segments, for inspection and threshold tuning."""
    by_id = {s.segment_id: s for s in record.segments}
    lines = [f"{result.video_id}: {len(result.triggered_ids)} triggered of {len(result.segments)} segments",
             f'{"#":>3} {"time":>13} {"score":>5} {"heur":>5} {"llm":>5} trig  types / reasons']
    for s in sorted(result.segments, key=lambda s: s.rank)[:top]:
        llm_p = "-" if s.llm is None else f"{llm_probability(s.llm):.2f}"
        lines.append(f"{s.rank:>3} {s.start:>6.1f}-{s.end:<6.1f} {s.score:>5.2f} {s.heuristic_score:>5.2f} "
                     f"{llm_p:>5} {'YES ' if s.triggered else 'no  '} {','.join(s.check_types) or '-'}"
                     f" | {'; '.join(s.reasons) or '-'}")
        text = by_id[s.segment_id].text_for_retrieval.replace("\n", " ")
        if text:
            lines.append(f"      {text[:110]}")
        if s.llm and s.llm.rationale:
            lines.append(f"      llm: {s.llm.rationale}")
        if s.llm_error:
            lines.append(f"      llm error: {s.llm_error}")
    return "\n".join(lines)