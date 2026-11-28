"""Merge per-frame OCR detections into text tracks (one subtitle = one track)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from ..config import OcrConfig
from ..schemas import OcrTrack
from .engine import OcrBox

_PUNCT = re.compile(r"[\s\W_]+", re.UNICODE)


def normalize_text(s: str) -> str:
    return _PUNCT.sub("", s).casefold()


def _center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


@dataclass
class _Track:
    obs: list[tuple[float, OcrBox]] = field(default_factory=list)

    @property
    def last_t(self) -> float:
        return self.obs[-1][0]

    @property
    def last_box(self) -> OcrBox:
        return self.obs[-1][1]


def build_tracks(frames: list[tuple[float, list[OcrBox]]], duration_s: float,
                 cfg: OcrConfig) -> list[OcrTrack]:
    """frames: [(timestamp, boxes_in_that_frame)] in time order."""
    step = 1.0 / cfg.sample_fps
    open_tracks: list[_Track] = []
    done: list[_Track] = []

    for t, boxes in frames:
        still_open = []
        for tr in open_tracks:  # retire tracks not seen for longer than max_gap_s
            (done if t - tr.last_t > cfg.max_gap_s + 1e-6 else still_open).append(tr)
        open_tracks = still_open

        used: set[int] = set()
        for b in boxes:
            nb = normalize_text(b.text)
            if not nb:
                continue
            best, best_sim = None, 0.0
            for i, tr in enumerate(open_tracks):
                if i in used:
                    continue
                prev = tr.last_box
                (cx, cy), (px, py) = _center(b.box), _center(prev.box)
                if abs(cx - px) > cfg.box_tol or abs(cy - py) > cfg.box_tol:
                    continue
                sim = SequenceMatcher(None, nb, normalize_text(prev.text)).ratio()
                if sim >= cfg.text_sim and sim > best_sim:
                    best, best_sim = i, sim
            if best is None:
                open_tracks.append(_Track(obs=[(t, b)]))
                used.add(len(open_tracks) - 1)
            else:
                open_tracks[best].obs.append((t, b))
                used.add(best)

    done.extend(open_tracks)
    done = [tr for tr in done if len(tr.obs) >= cfg.min_obs]
    done.sort(key=lambda tr: tr.obs[0][0])

    out: list[OcrTrack] = []
    for tid, tr in enumerate(done):
        # representative text: highest-confidence observation (longer text wins ties)
        best_obs = max(tr.obs, key=lambda o: (o[1].score, len(o[1].text)))[1]
        first = tr.obs[0][0]
        last = min(duration_s, tr.obs[-1][0] + step) if duration_s else tr.obs[-1][0] + step
        n = len(tr.obs)
        bbox = tuple(round(sum(o[1].box[k] for o in tr.obs) / n, 4) for k in range(4))
        out.append(OcrTrack(
            track_id=tid, text=best_obs.text, first_seen=round(first, 3), last_seen=round(last, 3),
            n_obs=n, mean_score=round(sum(o[1].score for o in tr.obs) / n, 4), bbox=bbox,  # type: ignore[arg-type]
            persistence=round(min(1.0, (last - first) / duration_s), 4) if duration_s else 0.0,
            tag=_tag(bbox, last - first, duration_s, cfg)))  # type: ignore[arg-type]
    return out


def _tag(bbox: tuple[float, float, float, float], span: float, duration_s: float, cfg: OcrConfig) -> str:
    """Heuristic labels (verify on a sample):
    - watermark_candidate: visible for most of the video and hugging an edge
    - subtitle: lower third of the frame and short-lived
    - overlay: everything else (titles, labels, scoreboards, captions in the middle)"""
    cx, cy = _center(bbox)
    persistence = span / duration_s if duration_s else 0.0
    near_edge = cy < 0.15 or cy > 0.85 or cx < 0.15 or cx > 0.85
    if persistence >= cfg.watermark_persistence and near_edge:
        return "watermark_candidate"
    if cy >= 0.65 and span <= 10.0:
        return "subtitle"
    return "overlay"
