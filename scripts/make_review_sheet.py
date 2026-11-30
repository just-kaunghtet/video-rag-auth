#!/usr/bin/env python
"""Create a BLIND review sheet to label segments yourself (builds a small dev set for the trigger).

    python scripts/make_review_sheet.py [--top 8] [--random 3] [--seed 0] [--out review]

Writes:
  review/trigger_review.csv      what you label (shuffled; no scores shown, so labels are not biased)
  review/trigger_review_key.csv  hidden scores/ranks used later by scripts/eval_review_sheet.py

Label every row in the `label` column with Y or N:
  Y = verifying this segment would need outside evidence (a checkable claim, a possible cut, reorder,
      splice or reused clip, a place/date/attribution that could be wrong, a person/object that may be fake)
  N = ordinary content that needs no outside evidence
Open the video at `start` to judge; the keyframe path shows what the system saw.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vidauth.cache import Cache  # noqa: E402
from vidauth.config import load_config  # noqa: E402
from vidauth.schemas import TriggerResult, VideoRecord  # noqa: E402


def mmss(t: float) -> str:
    return f"{int(t // 60):d}:{int(t % 60):02d}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--top", type=int, default=8, help="highest-ranked segments per video")
    ap.add_argument("--random", type=int, default=3, help="random lower-ranked segments per video")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="review")
    args = ap.parse_args()
    cache = Cache(load_config(args.config).paths.cache_root)
    rng = random.Random(args.seed)

    sheet, key = [], []
    for vid in cache.video_ids():
        res = cache.get(vid, "trigger", TriggerResult)
        rec = cache.get(vid, "records", VideoRecord)
        if res is None or rec is None:
            continue
        by_id = {s.segment_id: s for s in rec.segments}
        ranked = sorted(res.segments, key=lambda s: s.rank)
        top, rest = ranked[: args.top], ranked[args.top:]
        picks = [(s, "top") for s in top] + [(s, "random") for s in rng.sample(rest, min(args.random, len(rest)))]
        for s, kind in picks:
            seg = by_id[s.segment_id]
            kf = seg.keyframes[0].path if seg.keyframes else ""
            sheet.append({"video_id": vid, "segment_id": s.segment_id, "start": s.start, "end": s.end,
                          "start_mmss": mmss(s.start), "text": seg.text_for_retrieval.replace("\n", " ")[:400],
                          "keyframe": kf, "label": "", "notes": ""})
            key.append({"segment_id": s.segment_id, "video_id": vid, "sample": kind, "rank": s.rank,
                        "score": s.score, "triggered": int(s.triggered),
                        "video_top_n": len(top), "video_rest_n": len(rest)})

    rng.shuffle(sheet)       # blind: order does not reveal rank
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "trigger_review.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0].keys()))
        w.writeheader()
        w.writerows(sheet)
    with open(out / "trigger_review_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0].keys()))
        w.writeheader()
        w.writerows(key)
    print(f"wrote {len(sheet)} rows to {out / 'trigger_review.csv'} (label them Y/N); key in trigger_review_key.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())