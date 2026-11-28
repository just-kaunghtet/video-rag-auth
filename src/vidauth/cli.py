"""Command line: `vidauth run ...` and `vidauth report ...`."""
from __future__ import annotations

import argparse
import json
import sys

from .cache import Cache
from .config import load_config
from .report import write_report
from .scheduler import run_pipeline
from .stages import STAGE_ORDER
from .utils import discover_videos, setup_logging


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vidauth", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run pipeline stages over a folder of videos")
    r.add_argument("--config", default="configs/default.yaml")
    r.add_argument("--videos", help="video folder (default: paths.video_dir from config)")
    r.add_argument("--stages", nargs="+", choices=STAGE_ORDER, default=STAGE_ORDER)
    r.add_argument("--ids", nargs="+", help="only these video ids (file stems)")
    r.add_argument("--limit", type=int, help="only the first N videos")
    r.add_argument("--force", action="store_true", help="recompute even if cached")

    c = sub.add_parser("report", help="modality coverage report from the cache")
    c.add_argument("--config", default="configs/default.yaml")

    args = p.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)

    if args.cmd == "run":
        videos = discover_videos(args.videos or cfg.paths.video_dir, cfg.media.video_exts)
        if args.ids:
            videos = {k: v for k, v in videos.items() if k in set(args.ids)}
        if args.limit:
            videos = dict(list(videos.items())[: args.limit])
        if not videos:
            print("No videos found.", file=sys.stderr)
            return 1
        summary = run_pipeline(videos, cfg, args.stages, force=args.force)
        print(json.dumps(summary, indent=1))
        return 0

    rep = write_report(Cache(cfg.paths.cache_root))
    print(json.dumps(rep["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
