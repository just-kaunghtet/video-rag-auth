"""Coverage report over the cache: which modalities exist for which videos."""
from __future__ import annotations

import json
from pathlib import Path

from .cache import Cache
from .schemas import AsrResult, CaptionResult, OcrResult, SegmentResult, ShotResult, VideoMeta


def build_report(cache: Cache) -> dict:
    rows = []
    for vid in cache.video_ids():
        meta = cache.get(vid, "probe", VideoMeta)
        shots = cache.get(vid, "shots", ShotResult)
        asr = cache.get(vid, "asr", AsrResult)
        ocr = cache.get(vid, "ocr", OcrResult)
        segs = cache.get(vid, "segments", SegmentResult)
        caps = cache.get(vid, "captions", CaptionResult)
        rows.append({
            "video_id": vid,
            "duration_s": meta.duration_s if meta else None,
            "has_audio": meta.has_audio if meta else None,
            "n_shots": shots.n_shots if shots else None,
            "asr_done": asr is not None,
            "asr_no_speech": asr.flags.no_speech if asr else None,
            "asr_low_conf": asr.flags.low_conf if asr else None,
            "asr_language": asr.language if asr else None,
            "ocr_done": ocr is not None,
            "ocr_tracks": len(ocr.tracks) if ocr else None,
            "ocr_subtitle_tracks": sum(t.tag == "subtitle" for t in ocr.tracks) if ocr else None,
            "n_segments": len(segs.segments) if segs else None,
            "captions_total": len(caps.items) if caps else None,
            "captions_failed": sum(i.error is not None for i in caps.items) if caps else None,
        })

    def count(key, pred=lambda v: bool(v)):
        return sum(1 for r in rows if r[key] is not None and pred(r[key]))

    n = len(rows)
    summary = {
        "videos": n,
        "with_audio": count("has_audio"),
        "asr_done": count("asr_done"),
        "asr_no_speech": count("asr_no_speech"),
        "asr_low_conf": count("asr_low_conf"),
        "ocr_done": count("ocr_done"),
        "ocr_with_any_text": count("ocr_tracks", lambda v: v > 0),
        "ocr_with_subtitles": count("ocr_subtitle_tracks", lambda v: v > 0),
        "single_shot_videos": count("n_shots", lambda v: v == 1),
        "segments_done": count("n_segments"),
        "total_segments": sum(r["n_segments"] or 0 for r in rows),
        "captions_total": sum(r["captions_total"] or 0 for r in rows),
        "captions_failed": sum(r["captions_failed"] or 0 for r in rows),
    }
    return {"summary": summary, "videos": rows}


def write_report(cache: Cache, out: Path | None = None) -> dict:
    rep = build_report(cache)
    out = out or (cache.root / "_coverage_report.json")
    out.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return rep