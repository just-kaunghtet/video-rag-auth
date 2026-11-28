"""Frame extraction via ffmpeg (rotation-safe, exact timestamps) and a
Unicode-path-safe image reader (cv2.imread fails on non-ASCII paths on Windows)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .probe import require_ffmpeg, run_cmd


def extract_frames_fps(src: str | Path, out_dir: str | Path, fps: float = 1.0,
                       height: int = 720, quality: int = 3) -> list[tuple[float, Path]]:
    """Extract frames at a fixed rate. Returns [(timestamp_s, jpg_path), ...].
    Frame k is at t = k / fps (the fps filter emits the first frame at t=0)."""
    require_ffmpeg()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(src),
             "-vf", f"fps={fps},scale=-2:min(ih\\,{height})",
             "-q:v", str(quality), "-start_number", "0", str(out_dir / "%05d.jpg")])
    return [(i / fps, p) for i, p in enumerate(sorted(out_dir.glob("*.jpg")))]


def extract_frame_at(src: str | Path, t: float, dst: str | Path, height: int = 360) -> Path:
    """Grab a single frame at time t (use the proxy video for speed)."""
    require_ffmpeg()
    dst = Path(dst)
    run_cmd(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(src),
             "-frames:v", "1", "-vf", f"scale=-2:min(ih\\,{height})", "-q:v", "3", str(dst)])
    return dst


def read_image(path: str | Path) -> np.ndarray:
    """BGR image from disk; safe for Unicode paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img
