"""ffmpeg normalisation: low-res proxy video and 16 kHz mono audio."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .probe import require_ffmpeg, run_cmd


def make_proxy(src: str | Path, dst: str | Path, height: int = 360,
               fps: Optional[float] = None, crf: int = 28) -> Path:
    """Re-encode to a small, audio-free H.264 proxy. Never upscales.
    ffmpeg applies rotation metadata automatically, so the proxy is upright."""
    require_ffmpeg()
    dst = Path(dst)
    vf = f"scale=-2:min(ih\\,{height})"
    if fps:
        vf = f"fps={fps}," + vf
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-an", "-vf", vf,
             "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)])
    return dst


def extract_audio(src: str | Path, dst: str | Path, sample_rate: int = 16000) -> Path:
    """Extract mono PCM wav (what Whisper wants)."""
    require_ffmpeg()
    dst = Path(dst)
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1",
             "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dst)])
    return dst
