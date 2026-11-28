"""Pick a few visually distinct keyframes per segment from the 360p proxy."""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

from ..config import KeyframesConfig
from ..io.frames import extract_frames_fps, read_image
from ..schemas import Keyframe, KeyframeResult, SegmentResult


def signature(img_bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(img_bgr, (32, 18), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()


def select_diverse(sigs: np.ndarray, k: int, dup_threshold: float) -> list[int]:
    """Greedy farthest-point selection (L1 / mean abs diff). Starts from the first
    candidate (the segment opening), then repeatedly adds the frame most different
    from those already chosen, and stops when nothing is different enough
    (near-duplicate frames are never selected). Returns indices in time order."""
    n = len(sigs)
    if n == 0 or k <= 0:
        return []
    chosen = [0]
    min_dist = np.mean(np.abs(sigs - sigs[0]), axis=1)
    while len(chosen) < min(k, n):
        j = int(np.argmax(min_dist))
        if min_dist[j] < dup_threshold:
            break
        chosen.append(j)
        min_dist = np.minimum(min_dist, np.mean(np.abs(sigs - sigs[j]), axis=1))
    return sorted(chosen)


def select_keyframes(proxy_path: str | Path, video_id: str, segments: SegmentResult,
                     work_dir: Path, cfg: KeyframesConfig) -> KeyframeResult:
    work_dir = Path(work_dir)
    cand_dir = work_dir / "_kf_candidates"
    out_dir = work_dir / "keyframes"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    cands = extract_frames_fps(proxy_path, cand_dir, fps=cfg.candidate_fps, height=cfg.height)
    sigs = np.stack([signature(read_image(p)) for _, p in cands]) if cands else np.zeros((0, 576), np.float32)
    times = np.array([t for t, _ in cands])

    result: list[Keyframe] = []
    for seg in segments.segments:
        margin = min(cfg.edge_margin_s, seg.duration / 4)
        idx = np.where((times >= seg.start + margin) & (times < seg.end - margin))[0]
        if len(idx) == 0:  # very short segment: fall back to anything inside it
            idx = np.where((times >= seg.start) & (times < seg.end))[0]
        if len(idx) == 0:
            continue
        picked = select_diverse(sigs[idx], cfg.max_per_segment, cfg.dup_threshold)
        for k, local in enumerate(picked):
            gi = int(idx[local])
            dst = out_dir / f"{seg.segment_id}_{k}.jpg"
            shutil.copyfile(cands[gi][1], dst)
            result.append(Keyframe(segment_id=seg.segment_id, k=k, t=round(float(times[gi]), 3),
                                   path=str(dst)))
    shutil.rmtree(cand_dir, ignore_errors=True)
    return KeyframeResult(video_id=video_id, keyframes=result)