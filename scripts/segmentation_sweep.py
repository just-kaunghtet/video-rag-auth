#!/usr/bin/env python
"""Compare segmentation settings on the CACHED shots + ASR (CPU only, nothing is recomputed).

    python scripts/segmentation_sweep.py [--config configs/default.yaml]

Use it to pick segmentation.min_len_s / max_len_s BEFORE running the expensive stages
(keyframes, captions, records, embeddings, trigger), because changing them invalidates all of those.
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vidauth.asr.transcribe import speech_boundaries  # noqa: E402
from vidauth.cache import Cache  # noqa: E402
from vidauth.config import load_config  # noqa: E402
from vidauth.schemas import AsrResult, ShotResult, VideoMeta  # noqa: E402
from vidauth.segmentation.segmenter import build_segments  # noqa: E402

GRID = [(3, 15), (5, 20), (6, 30), (8, 30), (10, 45), (15, 60)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cache = Cache(cfg.paths.cache_root)

    data = []
    for vid in cache.video_ids():
        meta = cache.get(vid, "probe", VideoMeta)
        shots = cache.get(vid, "shots", ShotResult)
        asr = cache.get(vid, "asr", AsrResult)
        if meta and shots and asr:
            data.append((vid, meta, shots, asr))
    if not data:
        print("No videos with probe + shots + asr in the cache.")
        return 1

    total_s = sum(m.duration_s for _, m, _, _ in data)
    print(f"{len(data)} videos, {total_s / 60:.0f} min total, median video "
          f"{statistics.median(m.duration_s for _, m, _, _ in data):.0f}s")
    print(f"{'min':>4} {'max':>4} | {'segments':>8} {'per video (mean/med/max)':>26} | "
          f"{'seg length mean/med (s)':>24} | {'captions if 1 / 2 keyframes':>28}")
    for mn, mx in GRID:
        seg_cfg = cfg.segmentation.model_copy(update={"min_len_s": float(mn), "max_len_s": float(mx)})
        counts, lengths = [], []
        for vid, meta, shots, asr in data:
            pts = speech_boundaries(asr, seg_cfg.min_pause_s)
            res = build_segments(vid, meta.duration_s, shots.cuts, pts, seg_cfg)
            counts.append(len(res.segments))
            lengths += [s.duration for s in res.segments]
        n = sum(counts)
        print(f"{mn:>4} {mx:>4} | {n:>8} {statistics.mean(counts):>10.1f}/{statistics.median(counts):.0f}/{max(counts):<8}"
              f" | {statistics.mean(lengths):>12.1f}/{statistics.median(lengths):<9.1f}"
              f" | {n:>14} / {2 * n:<10}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())