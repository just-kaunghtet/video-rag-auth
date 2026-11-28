"""Shot boundary detection with PySceneDetect."""
from __future__ import annotations

from pathlib import Path

from ..config import ShotsConfig
from ..schemas import Shot, ShotResult


def detect_shots(video_path: str | Path, duration_s: float, cfg: ShotsConfig,
                 video_id: str = "") -> ShotResult:
    """Return contiguous, non-overlapping shots covering [0, duration_s].

    Run this on the low-res proxy: it is much faster and cut detection does not
    need full resolution. A video with no detected cut yields a single shot.
    """
    from scenedetect import AdaptiveDetector, ContentDetector, SceneManager, open_video

    video = open_video(str(video_path))
    fps = float(video.frame_rate) or 25.0
    min_len = max(1, int(round(cfg.min_scene_len_s * fps)))

    if cfg.detector == "adaptive":
        detector = AdaptiveDetector(adaptive_threshold=cfg.adaptive_threshold, min_scene_len=min_len)
    else:
        detector = ContentDetector(threshold=cfg.threshold, min_scene_len=min_len)

    manager = SceneManager()
    manager.add_detector(detector)
    manager.detect_scenes(video, show_progress=False)
    scenes = manager.get_scene_list()

    bounds: list[tuple[float, float]] = [(_secs(s), _secs(e)) for s, e in scenes]
    return ShotResult(video_id=video_id, detector=cfg.detector,
                      shots=_to_shots(bounds, duration_s))


def _secs(tc) -> float:
    """FrameTimecode -> seconds (`.seconds` in scenedetect >= 0.7, `.get_seconds()` before)."""
    return float(tc.seconds) if hasattr(tc, "seconds") else float(tc.get_seconds())


def _to_shots(bounds: list[tuple[float, float]], duration_s: float) -> list[Shot]:
    """Make shots contiguous and clamp them to the video duration."""
    if not bounds:
        return [Shot(idx=0, start=0.0, end=round(duration_s, 3))]
    starts = [0.0] + [b[0] for b in bounds[1:]]
    ends = starts[1:] + [duration_s]
    shots = []
    for s, e in zip(starts, ends):
        s, e = round(max(0.0, s), 3), round(min(duration_s, e), 3)
        if e > s:
            shots.append(Shot(idx=len(shots), start=s, end=e))
    return shots or [Shot(idx=0, start=0.0, end=round(duration_s, 3))]
