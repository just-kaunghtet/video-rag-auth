#!/usr/bin/env python
"""Build an unlabelled, grouped dataset manifest or assign stable splits."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vidauth.evaluation.dataset import (assign_grouped_splits, load_manifest, split_summary,
                                        write_manifest)
from vidauth.io.probe import probe_video
from vidauth.schemas import EvaluationSample
from vidauth.utils import discover_videos


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", default="data/raw/videos")
    parser.add_argument("--manifest", default="data/evaluation/manifest.jsonl")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--dev-fraction", type=float, default=0.2)
    parser.add_argument("--assign-splits", action="store_true")
    args = parser.parse_args()
    output = Path(args.manifest)

    if args.assign_splits:
        samples = assign_grouped_splits(
            load_manifest(output), seed=args.seed,
            train_fraction=args.train_fraction, dev_fraction=args.dev_fraction,
        )
    else:
        videos = discover_videos(args.videos, [".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"])
        samples = []
        for video_id, path in videos.items():
            meta = probe_video(path, video_id)
            samples.append(EvaluationSample(
                video_id=video_id, path=path.as_posix(), sha256=meta.sha256,
                duration_s=meta.duration_s, dataset="EVID-Bench",
                notes="Annotation required. Do not infer labels from trigger output.",
            ))
        samples = assign_grouped_splits(
            samples, seed=args.seed, train_fraction=args.train_fraction,
            dev_fraction=args.dev_fraction,
        )

    write_manifest(output, samples)
    print(json.dumps({"manifest": str(output), "summary": split_summary(samples)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
