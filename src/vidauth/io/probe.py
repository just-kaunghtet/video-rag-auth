"""ffprobe wrapper -> VideoMeta."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from ..schemas import VideoMeta


def require_ffmpeg() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        raise RuntimeError(
            f"{', '.join(missing)} not found on PATH. Install FFmpeg "
            "(Windows: `winget install Gyan.FFmpeg`; Ubuntu: `apt install ffmpeg`)."
        )


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-8:])
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd[:4])} ...\n{tail}")
    return proc


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _fraction(s: Optional[str]) -> float:
    if not s or s == "0/0":
        return 0.0
    if "/" in s:
        a, b = s.split("/", 1)
        return float(a) / float(b) if float(b) else 0.0
    return float(s)


def _rotation(stream: dict) -> int:
    rot = (stream.get("tags") or {}).get("rotate")
    if rot is not None:
        return int(float(rot)) % 360
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            return int(float(sd["rotation"])) % 360
    return 0


def probe_video(path: str | Path, video_id: Optional[str] = None, compute_hash: bool = True) -> VideoMeta:
    require_ffmpeg()
    path = Path(path)
    proc = run_cmd(["ffprobe", "-v", "error", "-print_format", "json",
                    "-show_format", "-show_streams", str(path)])
    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic")), None)
    if v is None:
        raise RuntimeError(f"No video stream in {path}")
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width, height = int(v["width"]), int(v["height"])
    if _rotation(v) in (90, 270):  # phone videos: stored landscape, displayed portrait
        width, height = height, width

    duration = info.get("format", {}).get("duration") or v.get("duration")
    fps = _fraction(v.get("avg_frame_rate")) or _fraction(v.get("r_frame_rate"))
    return VideoMeta(
        video_id=video_id or path.stem,
        path=str(path),
        sha256=file_sha256(path) if compute_hash else "",
        size_bytes=path.stat().st_size,
        duration_s=float(duration) if duration else 0.0,
        fps=fps,
        width=width,
        height=height,
        video_codec=v.get("codec_name"),
        has_audio=a is not None,
        audio_codec=a.get("codec_name") if a else None,
        audio_sample_rate=int(a["sample_rate"]) if a and a.get("sample_rate") else None,
    )
