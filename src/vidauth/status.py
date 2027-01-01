"""`vidauth status`: per-video stage completion plus basic size numbers and recent errors."""
from __future__ import annotations

import json
from collections import Counter

from .cache import Cache, source_fingerprint
from .config import Config
from .schemas import CaptionResult, SegmentResult, ShotResult, VideoMeta
from .stages import STAGE_ORDER, stage_hash

SYMBOL = {"ok": "ok", "stale": "STALE", "missing": "-"}


def build_status(cache: Cache, cfg: Config) -> dict:
    rows = []
    for vid in cache.video_ids():
        meta = cache.get(vid, "probe", VideoMeta)
        source_hash = None
        if meta:
            try:
                source_hash = source_fingerprint(meta.path)
            except (FileNotFoundError, OSError):
                source_hash = None
        hashes = {s: stage_hash(s, cfg, source_hash) for s in STAGE_ORDER}
        row: dict = {"video_id": vid}
        for s in STAGE_ORDER:
            row[s] = "ok" if cache.has(vid, s, hashes[s]) else ("stale" if cache.has(vid, s) else "missing")
        shots = cache.get(vid, "shots", ShotResult)
        segs = cache.get(vid, "segments", SegmentResult)
        caps = cache.get(vid, "captions", CaptionResult)
        row["duration_s"] = round(meta.duration_s, 1) if meta else None
        row["n_shots"] = shots.n_shots if shots else None
        row["n_segments"] = len(segs.segments) if segs else None
        row["n_captions"] = len(caps.items) if caps else None
        rows.append(row)

        # _errors.jsonl is an append-only history; hide errors for (video, stage) pairs that are
        # complete and up to date now, so only unresolved problems are listed.
    resolved = {(r["video_id"], s) for r in rows for s in STAGE_ORDER if r[s] == "ok"}
    errors: dict[str, dict] = {}
    err_file = cache.root / "_errors.jsonl"
    if err_file.exists():
        counts, last = Counter(), {}
        for line in err_file.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (rec["video_id"], rec["stage"]) in resolved:
                continue
            counts[rec["stage"]] += 1
            last[rec["stage"]] = f'{rec["video_id"]}: {rec["error"][:200]}'
        errors = {s: {"count": counts[s], "last": last[s]} for s in counts}

    done = {s: sum(r[s] == "ok" for r in rows) for s in STAGE_ORDER}
    return {"n_videos": len(rows), "stages_done": done, "videos": rows, "errors": errors}


def format_status(status: dict) -> str:
    cols = STAGE_ORDER
    head = f'{"video":<16}{"dur":>7}{"shots":>6}{"segs":>6}{"caps":>6}  ' + " ".join(f"{c[:5]:<5}" for c in cols)
    lines = [head, "-" * len(head)]
    for r in status["videos"]:
        fmt = lambda v: "-" if v is None else str(v)
        lines.append(f'{r["video_id"][:15]:<16}{fmt(r["duration_s"]):>7}{fmt(r["n_shots"]):>6}'
                     f'{fmt(r["n_segments"]):>6}{fmt(r["n_captions"]):>6}  '
                     + " ".join(f"{SYMBOL[r[c]]:<5}" for c in cols))
    lines.append("")
    lines.append("done per stage: " + ", ".join(f"{s}={n}/{status['n_videos']}" for s, n in status["stages_done"].items()))
    for stage, e in status["errors"].items():
        lines.append(f"errors [{stage}] x{e['count']}, last -> {e['last']}")
    return "\n".join(lines)
