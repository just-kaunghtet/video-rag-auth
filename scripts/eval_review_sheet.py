#!/usr/bin/env python
"""Score the trigger against your labels.

    python scripts/eval_review_sheet.py [--sheet review/trigger_review.csv] [--key review/trigger_review_key.csv]

Reports:
  precision of the top-ranked sample, the base rate of Y among random lower-ranked segments,
  the lift between them, an ESTIMATE of recall of the top-N selection (scaled from the random sample),
  and a threshold table on the labeled rows (biased toward top-ranked rows, indicative only).
"""
import argparse
import csv
import statistics

YES, NO = {"y", "yes", "1", "true"}, {"n", "no", "0", "false"}


def read(path, enc):
    with open(path, newline="", encoding=enc) as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="review/trigger_review.csv")
    ap.add_argument("--key", default="review/trigger_review_key.csv")
    args = ap.parse_args()
    sheet, key = read(args.sheet, "utf-8-sig"), {r["segment_id"]: r for r in read(args.key, "utf-8")}

    rows = []
    for r in sheet:
        lab = r["label"].strip().lower()
        if lab in YES | NO and r["segment_id"] in key:
            k = key[r["segment_id"]]
            rows.append({"y": int(lab in YES), "sample": k["sample"], "score": float(k["score"]),
                         "rank": int(k["rank"]), "triggered": int(k["triggered"]), "video": k["video_id"],
                         "top_n": int(k["video_top_n"]), "rest_n": int(k["video_rest_n"])})
    print(f"labeled rows: {len(rows)} of {len(sheet)}")
    top = [r for r in rows if r["sample"] == "top"]
    rnd = [r for r in rows if r["sample"] == "random"]
    if not top or not rnd:
        print("need labels in both the top and random samples")
        return 1

    p_top = statistics.mean(r["y"] for r in top)
    base = statistics.mean(r["y"] for r in rnd)
    print(f"top-ranked sample:    {len(top):>4} rows, Y rate (precision) {p_top:.2f}")
    print(f"random lower-ranked:  {len(rnd):>4} rows, Y rate (base rate)  {base:.2f}")
    print(f"lift: {p_top / base:.1f}x" if base > 0 else "lift: undefined (no Y among random rows)")

    per_video = {r["video"]: (r["top_n"], r["rest_n"]) for r in rows}
    n_top = sum(t for t, _ in per_video.values())
    n_rest = sum(r for _, r in per_video.values())
    pos_top, pos_rest = p_top * n_top, base * n_rest
    est_recall = pos_top / (pos_top + pos_rest) if pos_top + pos_rest else float("nan")
    print(f"estimated recall of the top-N selection: {est_recall:.2f} "
          f"(~{pos_top:.0f} positives in top-N, ~{pos_rest:.0f} in the rest; rough, from {len(rnd)} random rows)")

    print("\nthreshold table on labeled rows (biased toward top-ranked rows):")
    print(f"{'thr':>5}{'precision':>11}{'recall':>8}{'f1':>6}{'flagged':>9}")
    total_pos = sum(r["y"] for r in rows)
    for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        flagged = [r for r in rows if r["score"] >= t]
        tp = sum(r["y"] for r in flagged)
        p = tp / len(flagged) if flagged else 0.0
        rec = tp / total_pos if total_pos else 0.0
        f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
        print(f"{t:>5.1f}{p:>11.2f}{rec:>8.2f}{f1:>6.2f}{len(flagged):>9}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())