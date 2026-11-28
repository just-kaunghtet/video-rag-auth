"""Assemble per-segment records from ASR, OCR, keyframes and captions (pure Python)."""
from __future__ import annotations

from typing import Optional

from ..config import Config
from ..schemas import (AsrResult, CaptionResult, FrameCaption, KeyframeRecord, KeyframeResult,
                       OcrRef, OcrResult, SegmentFlags, SegmentRecord, SegmentResult, VideoMeta,
                       VideoRecord)


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for x in items:
        key = x.strip().casefold()
        if key and key not in seen:
            seen.add(key)
            out.append(x.strip())
    return out


def build_retrieval_text(asr_text: str, ocr_texts: list[str], captions: list[FrameCaption]) -> str:
    """One compact text per segment, used for embeddings and for claim generation prompts."""
    parts = []
    if asr_text:
        parts.append(f"Speech: {asr_text}")
    screen = _dedupe(ocr_texts + [t for c in captions for t in c.visible_text])
    if screen:
        parts.append("On-screen text: " + " | ".join(screen))
    visual = _dedupe([c.description for c in captions])
    if visual:
        parts.append("Visual: " + " ".join(visual))
    return "\n".join(parts)


def assemble_video_record(meta: VideoMeta, segments: SegmentResult, asr: AsrResult, ocr: OcrResult,
                          keyframes: KeyframeResult, captions: Optional[CaptionResult],
                          cfg: Config) -> VideoRecord:
    cap_by_key = {}
    if captions:
        cap_by_key = {(c.segment_id, c.t): c for c in captions.items}

    records: list[SegmentRecord] = []
    for seg in segments.segments:
        words = asr.words_in(seg.start, seg.end)
        asr_text = asr.text_in(seg.start, seg.end)
        asr_conf = round(sum(w.p for w in words) / len(words), 4) if words else None

        tracks = ocr.tracks_in(seg.start, seg.end, include_watermarks=True)
        to_ref = lambda t: OcrRef(text=t.text, tag=t.tag, first_seen=t.first_seen, last_seen=t.last_seen)
        main = [to_ref(t) for t in tracks if t.tag != "watermark_candidate"]
        marks = [to_ref(t) for t in tracks if t.tag == "watermark_candidate"]

        kf_records, caps = [], []
        for kf in keyframes.for_segment(seg.segment_id):
            item = cap_by_key.get((kf.segment_id, kf.t))
            cap = item.caption if item else None
            kf_records.append(KeyframeRecord(t=kf.t, path=kf.path, caption=cap))
            if cap:
                caps.append(cap)

        flags = SegmentFlags(
            no_audio=asr.flags.no_audio,
            no_speech=not words,
            low_asr_conf=asr_conf is not None and asr_conf < cfg.asr.low_conf_threshold,
            no_ocr=not main,
            no_captions=not caps,
        )
        records.append(SegmentRecord(
            segment_id=seg.segment_id, idx=seg.idx, start=seg.start, end=seg.end,
            boundary_start=seg.boundary_start, boundary_end=seg.boundary_end,
            asr_text=asr_text, asr_conf=asr_conf, ocr=main, watermarks=marks, keyframes=kf_records,
            flags=flags, text_for_retrieval=build_retrieval_text(asr_text, [r.text for r in main], caps)))

    prov = {"asr": asr.model, "ocr": ocr.engine}
    if captions:
        prov.update(captions_model=captions.model, captions_prompt=captions.prompt_version)
    return VideoRecord(video_id=meta.video_id, duration_s=meta.duration_s, width=meta.width,
                       height=meta.height, language=asr.language, provenance=prov, segments=records)