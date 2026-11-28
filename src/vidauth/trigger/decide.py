"""Combine cues + LLM judgment into per-segment trigger decisions for one video."""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..captions.ollama_client import OllamaClient
from ..config import TriggerConfig
from ..schemas import CHECK_TYPES, SegmentTrigger, TriggerResult, VideoRecord
from .cues import check_types_from_cues, compute_cues, noisy_or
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


def run_trigger(record: VideoRecord, emb: dict[str, np.ndarray], client: Optional[OllamaClient],
                cfg: TriggerConfig) -> TriggerResult:
    cues_all = compute_cues(record, emb, cfg)
    rows: list[SegmentTrigger] = []

    for i, seg in enumerate(record.segments):
        cues = cues_all[i]
        h = noisy_or(cues, cfg.weights)
        llm, err, p = None, None, None
        if client is not None and _wants_llm(record, i, h, cfg):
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

    # rank (1 = highest score), then trigger above the threshold within the per-video budget
    order = sorted(range(len(rows)), key=lambda i: (-rows[i].score, rows[i].idx))
    for rank, i in enumerate(order, start=1):
        rows[i].rank = rank
        over = rows[i].score >= cfg.threshold
        rows[i].triggered = (over and rank <= cfg.max_triggers) or rank <= cfg.min_triggers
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