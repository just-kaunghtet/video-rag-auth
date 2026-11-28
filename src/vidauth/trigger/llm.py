"""Text-only structured judgment: does this segment need external evidence, and what kind?"""
from __future__ import annotations

import logging
from typing import Optional

from pydantic import ValidationError

from ..captions.ollama_client import OllamaClient, OllamaError
from ..config import TriggerConfig
from ..schemas import LlmTriggerOut, SegmentRecord, VideoRecord

logger = logging.getLogger("vidauth.trigger")

PROMPT_VERSION = "v1"

INSTRUCTIONS = """You help a research pipeline decide which parts of a short video need external evidence to verify.
You see ONE segment (plus its neighbours) described by speech, on-screen text and frame descriptions,
and some automatic cue scores between 0 and 1.

Decide whether checking this segment would require looking outside the video (other videos or documents).
check_types, choose any that apply:
- claim: it states or shows a checkable fact (who, what, when, how many, a result, a quote)
- context: it implies a time, place or attribution that could be wrong
- provenance: the footage may come from a different source or event than the surrounding segments
  (abrupt change of scene, style, speaker, topic or watermark), or may be reused, reordered or cut
- identity: it depends on who a person is or on whether an object or person is authentic
Do NOT judge whether anything is true or false. Do not use outside knowledge about the topic.
Ordinary scene changes and small talk usually need no evidence.
Return a single JSON object with exactly these keys: needs_evidence (boolean),
check_types (list of strings from the list above, empty if none), statements (up to 3 short checkable
statements, empty if none), confidence (number 0-1), rationale (at most 25 words). No text outside the JSON."""

_SCHEMA = LlmTriggerOut.model_json_schema()


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def build_prompt(record: VideoRecord, i: int, cues: dict[str, float], cfg: TriggerConfig) -> str:
    seg = record.segments[i]
    prev = record.segments[i - 1] if i > 0 else None
    nxt = record.segments[i + 1] if i + 1 < len(record.segments) else None

    def block(s: Optional[SegmentRecord], limit: int) -> str:
        return _clip(s.text_for_retrieval, limit) if s and s.text_for_retrieval else "(nothing)"

    cue_line = ", ".join(f"{k}={v:.2f}" for k, v in cues.items())
    return (
        f"{INSTRUCTIONS}\n\n"
        f"Video position: segment {i + 1} of {len(record.segments)}, {seg.start:.1f}s-{seg.end:.1f}s "
        f"(video length {record.duration_s:.0f}s). The segment starts at: {seg.boundary_start}.\n"
        f"Flags: no_speech={seg.flags.no_speech}, no_ocr={seg.flags.no_ocr}, no_captions={seg.flags.no_captions}.\n"
        f"Automatic cues: {cue_line}\n\n"
        f"PREVIOUS SEGMENT:\n{block(prev, cfg.context_chars)}\n\n"
        f"THIS SEGMENT:\n{block(seg, cfg.segment_chars)}\n\n"
        f"NEXT SEGMENT:\n{block(nxt, cfg.context_chars)}\n"
    )


def judge_segment(client: OllamaClient, record: VideoRecord, i: int, cues: dict[str, float],
                  cfg: TriggerConfig) -> tuple[Optional[LlmTriggerOut], Optional[str]]:
    """Returns (judgment, error). Never raises for model problems; a dead server does raise."""
    prompt = build_prompt(record, i, cues, cfg)
    options = {"temperature": cfg.temperature, "num_ctx": cfg.num_ctx, "num_predict": cfg.num_predict}
    error = ""
    for _ in range(cfg.max_retries + 1):
        try:
            res = client.complete_json(cfg.endpoint, cfg.model, prompt, [], _SCHEMA, options,
                                       cfg.keep_alive, think=cfg.think)
            if res.parsed is None:
                error = "model did not return valid JSON"
                continue
            return LlmTriggerOut.model_validate(res.parsed), None
        except ValidationError as e:
            error = f"schema validation failed: {e.errors()[0]['msg']}"
        except OllamaError as e:
            error = str(e)
            if "Cannot reach" in error:
                raise
    logger.warning("trigger judgment failed for %s: %s", record.segments[i].segment_id, error)
    return None, error


def llm_probability(out: LlmTriggerOut) -> float:
    """Probability that the segment needs evidence according to the model."""
    return out.confidence if out.needs_evidence else 1.0 - out.confidence