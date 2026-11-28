"""Sample frames, run OCR, merge into tracks -> OcrResult."""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

from ..config import OcrConfig
from ..io.frames import extract_frames_fps, read_image
from ..schemas import OcrResult
from .engine import OcrBox, OcrEngine
from .tracks import build_tracks


def _signature(img: np.ndarray) -> np.ndarray:
    small = cv2.resize(img, (32, 18), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


def run_ocr(video_path: str | Path, video_id: str, duration_s: float, work_dir: Path,
            engine: OcrEngine, cfg: OcrConfig) -> OcrResult:
    frames_dir = Path(work_dir) / "ocr_frames"
    frames = extract_frames_fps(video_path, frames_dir, fps=cfg.sample_fps, height=cfg.frame_height)

    observations: list[tuple[float, list[OcrBox]]] = []
    prev_sig, prev_boxes, with_text = None, [], 0
    for t, path in frames:
        img = read_image(path)
        sig = _signature(img)
        if prev_sig is not None and float(np.mean(np.abs(sig - prev_sig))) < cfg.skip_diff:
            boxes = prev_boxes  # frame is (almost) unchanged -> reuse previous result
        else:
            boxes = engine.read(img)
        prev_sig, prev_boxes = sig, boxes
        observations.append((t, boxes))
        with_text += bool(boxes)

    if not cfg.keep_frames:
        shutil.rmtree(frames_dir, ignore_errors=True)

    tracks = build_tracks(observations, duration_s, cfg)
    return OcrResult(video_id=video_id, engine=engine.name, sample_fps=cfg.sample_fps,
                     frames_sampled=len(frames), frames_with_text=with_text, tracks=tracks)
