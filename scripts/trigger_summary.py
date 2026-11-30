#!/usr/bin/env python
"""Summarise trigger results over all cached videos (sanity check before building on them).

    python scripts/trigger_summary.py [--config configs/default.yaml]

Look for: videos with zero triggers, videos where most segments trigger, cues that are
active almost everywhere (useless) or almost nowhere (never contribute), and LLM errors.
"""
import argparse
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vidauth.cache import Cache  # noqa: E402
from vidauth.config import load_config  # noqa: E402
from vidauth.schemas import TriggerResult  # noqa: E402

CUES = ["claim", "onscreen", "visual_discontinuity", "topic_shift", "watermark_change"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cache = Cache(load_config(args.config).paths.cache_root)

    results = [(v, cache.get(v, "trigger", TriggerResult)) for v in cache.video_ids()]
    results = [(v, r) for v, r in results if r is not None]
    if not results:
        print("No trigger results in the cache.")
        return 1

    print(f"{'video':<16}{'segs':>6}{'trig':>6}{'%':>6}{'top':>6}{'llm':>5}{'llm_err':>8}")
    all_segs, flags = [], []
    type_counts = Counter()
    for vid, res in results:
        n, k = len(res.segments), len(res.triggered_ids)
        llm_calls = sum(1 for s in res.segments if s.llm is not None or s.llm_error)
        llm_err = sum(1 for s in res.segments if s.llm_error)
        top = max(s.score for s in res.segments) if res.segments else 0.0
        print(f"{vid[:15]:<16}{n:>6}{k:>6}{100 * k / max(n, 1):>6.0f}{top:>6.2f}{llm_calls:>5}{llm_err:>8}")
        if k == 0:
            flags.append(f"{vid}: nothing triggered")
        if n and k / n > 0.4:
            flags.append(f"{vid}: {100 * k / n:.0f}% of segments triggered")
        all_segs += res.segments
        for s in res.segments:
            if s.triggered:
                type_counts.update(s.check_types or ["(none)"])

    n_all, n_trig = len(all_segs), sum(s.triggered for s in all_segs)
    print(f"\ntotal: {len(results)} videos, {n_all} segments, {n_trig} triggered ({100 * n_trig / n_all:.1f}%), "
          f"median triggers per video {statistics.median(len(r.triggered_ids) for _, r in results):.0f}")
    print(f"LLM judged {sum(1 for s in all_segs if s.llm is not None)} segments; "
          f"{sum(1 for s in all_segs if s.llm_error)} errors")

    print("\ncue activity (share of ALL segments with cue >= 0.5, mean cue value):")
    for cue in CUES:
        vals = [s.cues.get(cue, 0.0) for s in all_segs]
        print(f"  {cue:<22}{100 * sum(v >= 0.5 for v in vals) / n_all:>6.1f}%   mean {statistics.mean(vals):.3f}")

    print("\ncheck types among triggered segments:", dict(type_counts) or "none")
    if flags:
        print("\nto inspect:")
        for f in flags:
            print("  -", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())