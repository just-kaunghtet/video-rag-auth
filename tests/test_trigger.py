import numpy as np

from vidauth.config import TriggerConfig
from vidauth.schemas import (LlmTriggerOut, OcrRef, Segment, SegmentRecord, SegmentResult, VideoRecord)
from vidauth.trigger.cues import (adjacent_cosine_distance, claim_cue, compute_cues, noisy_or, onscreen_cue,
                                  robust_z, squash, watermark_change)
from vidauth.trigger.decide import fuse, run_trigger
from vidauth.trigger.eval import gold_segment_ids, recall_at_k, sweep_thresholds, trigger_metrics
from vidauth.trigger.llm import llm_probability


def _record(n=8, texts=None, watermarks=None):
    segs = []
    for i in range(n):
        segs.append(SegmentRecord(
            segment_id=f"v_s{i:03d}", idx=i, start=5.0 * i, end=5.0 * (i + 1),
            boundary_start="start" if i == 0 else "cut", boundary_end="end" if i == n - 1 else "cut",
            asr_text=(texts or {}).get(i, ""), text_for_retrieval=(texts or {}).get(i, ""),
            watermarks=[OcrRef(text=w, tag="watermark_candidate", first_seen=0, last_seen=1)
                        for w in (watermarks or {}).get(i, [])]))
    return VideoRecord(video_id="v", duration_s=5.0 * n, width=640, height=360, segments=segs)


def test_claim_cue_rewards_checkable_text():
    assert claim_cue("") == 0.0
    plain = claim_cue("we just walk around and talk about stuff today")
    rich = claim_cue("Police said 12 people died in Paris on March 3, 2024 according to officials")
    assert rich > 0.8 and plain < 0.2


def test_onscreen_cue_prefers_place_date_and_numbers():
    assert onscreen_cue([]) == 0.0
    assert onscreen_cue(["London, United Kingdom"]) == 0.9
    assert onscreen_cue(["SUBSCRIBE"]) == 0.4


def test_robust_z_and_squash_flag_the_outlier():
    d = np.array([np.nan, 0.1, 0.12, 0.11, 0.1, 0.13, 0.9, 0.12])
    z = robust_z(d)
    assert np.isnan(z[0]) and z[6] > 5 and abs(z[1]) < 1
    s = squash(z, mid=2.0, scale=0.75)
    assert s[6] > 0.95 and s[1] < 0.1 and s[0] == 0.0


def test_robust_z_needs_enough_points():
    assert np.isnan(robust_z(np.array([np.nan, 0.1, 0.9]))).all()


def test_adjacent_cosine_distance_handles_missing_vectors():
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    d = adjacent_cosine_distance([a, a, b, None, b])
    assert np.isnan(d[0]) and abs(d[1]) < 1e-6 and abs(d[2] - 1.0) < 1e-6 and np.isnan(d[3]) and np.isnan(d[4])


def test_watermark_change_detects_source_switch():
    rec = _record(4, watermarks={0: ["@alice"], 1: ["@alice"], 2: ["@bob"], 3: ["@bob"]})
    assert watermark_change(rec).tolist() == [0.0, 0.0, 1.0, 0.0]


def test_noisy_or_monotone_and_bounded():
    w = {"a": 0.6, "b": 0.5}
    assert noisy_or({"a": 0, "b": 0}, w) == 0.0
    assert noisy_or({"a": 1, "b": 0}, w) == 0.6
    assert noisy_or({"a": 1, "b": 1}, w) > noisy_or({"a": 1, "b": 0}, w)
    assert noisy_or({"zzz": 1}, w) == 0.0          # unknown cue has no weight


def test_llm_probability_and_fusion():
    yes = LlmTriggerOut(needs_evidence=True, confidence=0.8)
    no = LlmTriggerOut(needs_evidence=False, confidence=0.9)
    assert llm_probability(yes) == 0.8 and abs(llm_probability(no) - 0.1) < 1e-9
    assert fuse(0.5, None, 0.4) == 0.5 and fuse(0.5, 0.9, 0.4) == round(0.4 * 0.5 + 0.6 * 0.9, 4)


def test_llm_out_coercion_filters_bad_types_and_clamps():
    out = LlmTriggerOut.model_validate({"needs_evidence": "yes", "check_types": ["Claim", "magic"],
                                        "statements": "one thing", "confidence": 7})
    assert out.needs_evidence and out.check_types == ["claim"] and out.statements == ["one thing"]
    assert out.confidence == 1.0


def test_run_trigger_without_llm_ranks_and_caps():
    texts = {2: "Police said 12 people died in Paris on March 3, 2024", 5: "nothing much here at all today"}
    rec = _record(8, texts=texts)
    emb = {"text": np.zeros((8, 4), np.float16), "text_valid": np.zeros(8, bool),
           "image": np.zeros((0, 3), np.float16), "image_segment_idx": np.zeros(0, np.int32)}
    cfg = TriggerConfig(llm_mode="none", threshold=0.4, max_triggers=3)
    res = run_trigger(rec, emb, None, cfg)
    assert res.segments[2].rank == 1 and res.segments[2].triggered and "claim" in res.segments[2].check_types
    assert res.triggered_ids == ["v_s002"]
    assert sorted(s.rank for s in res.segments) == list(range(1, 9))


def test_min_triggers_forces_top_segments_even_below_threshold():
    rec = _record(4)
    emb = {"text": np.zeros((4, 2), np.float16), "text_valid": np.zeros(4, bool),
           "image": np.zeros((0, 2), np.float16), "image_segment_idx": np.zeros(0, np.int32)}
    res = run_trigger(rec, emb, None, TriggerConfig(llm_mode="none", threshold=0.9, min_triggers=1))
    assert len(res.triggered_ids) == 1

def _emb(img, n):
    return {"text": np.zeros((n, 2), np.float16), "text_valid": np.zeros(n, bool),
            "image": img.astype(np.float16), "image_segment_idx": np.arange(n, dtype=np.int32)}


def test_persistent_source_switch_flags_only_the_switch_segment():
    n = 10
    rec = _record(n)
    img = np.zeros((n, 3), np.float32)
    img[:, 0] = 1.0
    img[6:] = [0.0, 1.0, 0.0]                      # new source from segment 6 onwards
    cues = compute_cues(rec, _emb(img, n), TriggerConfig())
    assert cues[6]["visual_discontinuity"] > 0.9
    assert max(c["visual_discontinuity"] for i, c in enumerate(cues) if i != 6) < 0.2
    res = run_trigger(rec, _emb(img, n), None, TriggerConfig(llm_mode="none", threshold=0.5))
    assert "provenance" in res.segments[6].check_types and res.segments[6].triggered


def test_inserted_clip_flags_both_its_entry_and_exit():
    n = 10
    rec = _record(n)
    img = np.zeros((n, 3), np.float32)
    img[:, 0] = 1.0
    img[6] = [0.0, 1.0, 0.0]                        # one foreign segment, then back to the original
    cues = compute_cues(rec, _emb(img, n), TriggerConfig())
    assert cues[6]["visual_discontinuity"] > 0.9 and cues[7]["visual_discontinuity"] > 0.9
    assert max(c["visual_discontinuity"] for i, c in enumerate(cues) if i not in (6, 7)) < 0.2


def test_slow_drift_is_not_a_discontinuity():
    n = 10
    rec = _record(n)
    img = np.zeros((n, 3), np.float32)
    img[:, 0] = 1.0
    img[:, 1] = np.linspace(0.0, 0.05, n)           # gradual change of direction, no splice
    cues = compute_cues(rec, _emb(img, n), TriggerConfig())
    assert max(c["visual_discontinuity"] for c in cues) < 0.2

def test_eval_helpers():
    segs = SegmentResult(video_id="v", segments=[
        Segment(idx=i, segment_id=f"v_s{i:03d}", start=5.0 * i, end=5.0 * (i + 1),
                boundary_start="cut", boundary_end="cut") for i in range(4)])
    assert gold_segment_ids(segs, [[6.0, 11.0]]) == {"v_s001", "v_s002"}
    m = trigger_metrics({"v_s001", "v_s003"}, {"v_s001", "v_s002"}, 4)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["trigger_rate"] == 0.5

    rec = _record(4, texts={1: "Police said 12 people died in Paris on March 3, 2024"})
    emb = {"text": np.zeros((4, 2), np.float16), "text_valid": np.zeros(4, bool),
           "image": np.zeros((0, 2), np.float16), "image_segment_idx": np.zeros(0, np.int32)}
    res = run_trigger(rec, emb, None, TriggerConfig(llm_mode="none"))
    assert recall_at_k(res, {"v_s001"}, ks=(1,)) == {1: 1.0}
    rows = sweep_thresholds({"v": res}, {"v": {"v_s001"}}, thresholds=(0.3, 0.9))
    assert rows[0]["recall"] == 1.0 and rows[1]["recall"] == 0.0