"""Command line for pipeline execution and evidence inspection."""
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

    st = sub.add_parser("status", help="per-video stage completion, sizes and recent errors")
    st.add_argument("--config", default="configs/default.yaml")

    m = sub.add_parser("check-model", help="test the caption model, JSON enforcement and speed on this Ollama")
    m.add_argument("--config", default="configs/default.yaml")

    tg = sub.add_parser("triggers", help="show the most suspicious segments of one video")
    tg.add_argument("--config", default="configs/default.yaml")
    tg.add_argument("--id", required=True, help="video id")
    tg.add_argument("--top", type=int, default=15)

    ev = sub.add_parser("evidence", help="inspect retrieved source documents for one video")
    ev.add_argument("--config", default="configs/default.yaml")
    ev.add_argument("--id", required=True, help="video id")
    ev.add_argument("--top", type=int, default=5)

    rel = sub.add_parser("relations", help="inspect support/refute/unknown evidence relations")
    rel.add_argument("--config", default="configs/default.yaml")
    rel.add_argument("--id", required=True, help="video id")

    adj = sub.add_parser("adjudication", help="inspect claim-level evidence sufficiency and conflict")
    adj.add_argument("--config", default="configs/default.yaml")
    adj.add_argument("--id", required=True, help="video id")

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

    if args.cmd == "status":
        from .status import build_status, format_status
        print(format_status(build_status(Cache(cfg.paths.cache_root), cfg)))
        return 0

    if args.cmd == "check-model":
        from .captions.check import check_model
        from .captions.ollama_client import OllamaError
        try:
            print(json.dumps(check_model(cfg), indent=1, ensure_ascii=False))
        except OllamaError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        return 0

    if args.cmd == "triggers":
        from .schemas import TriggerResult, VideoRecord
        from .trigger.decide import format_triggers
        cache = Cache(cfg.paths.cache_root)
        res = cache.require(args.id, "trigger", TriggerResult)
        rec = cache.require(args.id, "records", VideoRecord)
        print(format_triggers(res, rec, args.top))
        return 0

    if args.cmd == "evidence":
        from .schemas import RetrievalResult
        result = Cache(cfg.paths.cache_root).require(args.id, "retrieval", RetrievalResult)
        print(f"{result.video_id}: {result.n_documents} local documents in corpus")
        for claim in result.claims:
            print(f"\n{claim.claim_id}: {claim.query}")
            if not claim.evidence:
                print("  no matching documents")
            for item in claim.evidence[:args.top]:
                source = " | ".join(part for part in (item.publisher, item.published_at, item.url) if part)
                print(f"  [{item.rank}] {item.title or item.doc_id} score={item.score:.6g}")
                if source:
                    print(f"      {source}")
                print(f"      {item.excerpt}")
        return 0

    if args.cmd == "relations":
        from .schemas import RelationResult
        result = Cache(cfg.paths.cache_root).require(args.id, "relations", RelationResult)
        for claim in result.claims:
            print(f"\n{claim.claim_id}: support groups={len(claim.independent_support_groups)}, "
                  f"refute groups={len(claim.independent_refute_groups)}")
            for item in claim.relations:
                note = f" duplicate of {item.duplicate_of}" if item.duplicate_of else ""
                error = f" error={item.error}" if item.error else ""
                print(f"  {item.label:10} conf={item.confidence:.2f} {item.doc_id}{note}{error}")
                if item.rationale:
                    print(f"    {item.rationale}")
        return 0

    if args.cmd == "adjudication":
        from .schemas import AdjudicationResult
        result = Cache(cfg.paths.cache_root).require(args.id, "adjudication", AdjudicationResult)
        for claim in result.claims:
            print(f"{claim.claim_id}: {claim.decision} raw_truth_score={claim.raw_truth_score:.3f}")
            print(f"  support={claim.support_score:.3f} refute={claim.refute_score:.3f}")
            print(f"  {claim.rationale}")
        return 0

    rep = write_report(Cache(cfg.paths.cache_root))
    print(json.dumps(rep["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
