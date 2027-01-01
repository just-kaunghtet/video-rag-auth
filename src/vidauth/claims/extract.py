"""Deterministic claim extraction for the first downstream milestone."""
from __future__ import annotations

import re

from ..schemas import Claim, ClaimResult, TriggerResult, VideoRecord

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
_CJK_SENTENCE_SPLIT = re.compile(r"(?<=[。！？])\s*")
_CONJUNCTION = re.compile(r"\b(?:and|but|while|because|although)\b|以及|但是|并且", re.IGNORECASE)
_CONTEXT_REFERENCE = re.compile(
    r"^(?:(?:it|he|she|they|this|that|these|those|here|there|today|yesterday)\b|现在|这里|他|她|它|他们)",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).strip(" .")


def _sentences(text: str) -> list[str]:
    parts = []
    for line in text.splitlines():
        parts.extend(_SENTENCE_SPLIT.split(line))
    out = []
    for part in parts:
        out.extend(_CJK_SENTENCE_SPLIT.split(part))
    return [sentence for sentence in (_clean(x) for x in out) if sentence]


def _review_flags(text: str, modality: str, low_asr_conf: bool) -> list[str]:
    flags = []
    if _CONJUNCTION.search(text):
        flags.append("possible_multiple_propositions")
    if _CONTEXT_REFERENCE.match(text):
        flags.append("context_dependent_reference")
    if modality == "on_screen_text":
        flags.append("ocr_text_requires_verification")
    if modality == "speech" and low_asr_conf:
        flags.append("low_asr_confidence")
    return flags


def extract_claims(record: VideoRecord, triggers: TriggerResult, min_chars: int = 8,
                   min_ocr_chars: int = 3) -> ClaimResult:
    triggered = {item.segment_id: item for item in triggers.segments if item.triggered}
    claims: list[Claim] = []
    for segment in record.segments:
        trigger = triggered.get(segment.segment_id)
        if trigger is None:
            continue
        candidates = []
        for ordinal, sentence in enumerate(_sentences(segment.asr_text), start=1):
            if len(sentence) < min_chars:
                continue
            candidates.append((
                sentence, "speech", f"{segment.segment_id}_speech_{ordinal:03d}",
                segment.start, segment.end,
            ))
        for ordinal, item in enumerate(segment.ocr, start=1):
            start = max(segment.start, item.first_seen)
            end = min(segment.end, item.last_seen)
            for sentence_idx, sentence in enumerate(_sentences(item.text), start=1):
                if len(sentence) < min_ocr_chars or end <= start:
                    continue
                candidates.append((
                    sentence, "on_screen_text",
                    f"{segment.segment_id}_ocr_{ordinal:03d}_{sentence_idx:03d}", start, end,
                ))

        for ordinal, (sentence, modality, source_id, start, end) in enumerate(candidates, start=1):
            flags = _review_flags(sentence, modality, segment.flags.low_asr_conf)
            claims.append(Claim(
                claim_id=f"{record.video_id}_{segment.segment_id}_c{ordinal:03d}",
                segment_id=segment.segment_id, start=start, end=end, text=sentence,
                check_type=(trigger.check_types or ["claim"])[0],
                sources=[{"source_id": source_id, "modality": modality, "start": start,
                          "end": end, "text": sentence}],
                trigger_score=round(min(1.0, max(0.0, trigger.score)), 3),
                self_contained=False if "context_dependent_reference" in flags else None,
                review_flags=flags,
            ))
    return ClaimResult(video_id=record.video_id, claims=claims)
