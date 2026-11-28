"""Hybrid temporal segmentation (Step 2).

Candidate boundaries = shot cuts + speech boundaries (sentence ends / pauses).
  1. speech boundaries within `snap_tol_s` of a cut snap onto the cut
  2. segments shorter than `min_len_s` are merged into a neighbour (the weaker
     boundary is removed: speech-only boundaries go before shot cuts)
  3. segments longer than `max_len_s` are split, preferably at speech pauses,
     otherwise into equal windows
The result is contiguous, non-overlapping and covers [0, duration].
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..config import SegmentationConfig
from ..schemas import Segment, SegmentResult


@dataclass
class _Bound:
    t: float
    kinds: frozenset

    @property
    def strength(self) -> int:
        return (3 if "cut" in self.kinds else 0) + (1 if "speech" in self.kinds else 0)

    @property
    def kind(self) -> str:
        return "+".join(k for k in ("cut", "speech") if k in self.kinds)


def build_segments(video_id: str, duration_s: float, cuts: list[float],
                   speech_points: list[float], cfg: SegmentationConfig) -> SegmentResult:
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if cfg.max_len_s < 2 * cfg.min_len_s:
        raise ValueError("max_len_s must be at least 2 * min_len_s")

    cut_list = sorted({round(c, 3) for c in cuts if 0 < c < duration_s})
    speech = sorted({round(s, 3) for s in speech_points if 0 < s < duration_s})

    # 1. combine candidates, snapping speech boundaries onto nearby cuts
    kinds: dict[float, set[str]] = {c: {"cut"} for c in cut_list}
    for sp in speech:
        near = min(cut_list, key=lambda c: abs(c - sp), default=None)
        if near is not None and abs(near - sp) <= cfg.snap_tol_s:
            kinds[near].add("speech")
        else:
            kinds.setdefault(sp, set()).add("speech")
    bounds = [_Bound(t, frozenset(k)) for t, k in sorted(kinds.items())]

    # 2. merge short segments
    while len(bounds) > 0:
        edges = [0.0] + [b.t for b in bounds] + [duration_s]
        durs = [edges[i + 1] - edges[i] for i in range(len(edges) - 1)]
        short = [(d, i) for i, d in enumerate(durs) if d < cfg.min_len_s - 1e-9]
        if not short:
            break
        _, i = min(short)
        options = ([i - 1] if i > 0 else []) + ([i] if i < len(bounds) else [])

        def key(j: int):  # weakest boundary first; tie -> smaller merged segment
            neighbour = durs[i - 1] if j == i - 1 else durs[i + 1]
            return (bounds[j].strength, durs[i] + neighbour)

        bounds.pop(min(options, key=key))

    edges = [0.0] + [b.t for b in bounds] + [duration_s]
    edge_kinds = ["start"] + [b.kind for b in bounds] + ["end"]

    # 3. split long segments
    pieces: list[tuple[float, float, str, str]] = []
    for i in range(len(edges) - 1):
        s, e = edges[i], edges[i + 1]
        if e - s <= cfg.max_len_s + 1e-9:
            pieces.append((s, e, edge_kinds[i], edge_kinds[i + 1]))
            continue
        pts = _split_points(s, e, speech, cfg)
        cut_edges = [s] + [p for p, _ in pts] + [e]
        cut_kinds = [edge_kinds[i]] + [k for _, k in pts] + [edge_kinds[i + 1]]
        for j in range(len(cut_edges) - 1):
            pieces.append((cut_edges[j], cut_edges[j + 1], cut_kinds[j], cut_kinds[j + 1]))

    segments = [
        Segment(idx=n, segment_id=f"{video_id}_s{n:03d}", start=round(s, 3), end=round(e, 3),
                boundary_start=ks, boundary_end=ke)
        for n, (s, e, ks, ke) in enumerate(pieces) if e - s > 1e-6
    ]
    return SegmentResult(video_id=video_id, segments=segments)


def _split_points(s: float, e: float, speech: list[float],
                  cfg: SegmentationConfig) -> list[tuple[float, str]]:
    """Split [s, e] into n <= max_len pieces; snap to speech pauses when it keeps every
    piece within [min_len, max_len], else use equal windows."""
    n = math.ceil((e - s) / cfg.max_len_s)
    step = (e - s) / n
    window = cfg.split_window_frac * step
    cands = [p for p in speech if s + cfg.min_len_s <= p <= e - cfg.min_len_s]

    pts: list[tuple[float, str]] = []
    last = s
    for i in range(1, n):
        target = s + i * step
        ok = [c for c in cands
              if abs(c - target) <= window
              and cfg.min_len_s <= c - last <= cfg.max_len_s
              and (e - c) <= cfg.max_len_s * (n - i)]
        if ok:
            c = min(ok, key=lambda x: abs(x - target))
            pts.append((round(c, 3), "split-speech"))
            last = c
        else:
            pts.append((round(target, 3), "split-fixed"))
            last = target

    edges = [s] + [p for p, _ in pts] + [e]
    if any(edges[j + 1] - edges[j] > cfg.max_len_s + 1e-6 or edges[j + 1] - edges[j] < cfg.min_len_s - 1e-6
           for j in range(len(edges) - 1)):
        pts = [(round(s + i * step, 3), "split-fixed") for i in range(1, n)]  # always valid
    return pts