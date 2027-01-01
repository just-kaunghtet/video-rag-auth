import numpy as np

from conftest import needs_ffmpeg
from vidauth.cache import Cache, source_fingerprint
from vidauth.config import Config
from vidauth.keyframes.select import select_diverse
from vidauth.scheduler import run_pipeline
from vidauth.schemas import KeyframeResult, SegmentResult


def test_select_diverse_drops_duplicates_and_keeps_distinct_frames():
    a, b = np.zeros(576, np.float32), np.full(576, 100.0, np.float32)
    sigs = np.stack([a, a + 0.5, b, b + 0.5, a + 1.0])
    picked = select_diverse(sigs, k=3, dup_threshold=4.0)
    assert len(picked) == 2 and picked[0] == 0 and picked[1] in (2, 3)   # only two distinct looks


def test_select_diverse_respects_k_and_order():
    sigs = np.stack([np.full(576, v, np.float32) for v in (0, 50, 100, 150, 200)])
    picked = select_diverse(sigs, k=3, dup_threshold=4.0)
    assert len(picked) == 3 and picked == sorted(picked) and picked[0] == 0


def test_select_diverse_empty():
    assert select_diverse(np.zeros((0, 576), np.float32), 3, 4.0) == []


@needs_ffmpeg
def test_keyframes_stage_on_synthetic_video(synthetic_video, tmp_path):
    from vidauth.schemas import AsrFlags, AsrResult
    cfg = Config()
    cfg.paths.cache_root = str(tmp_path / "cache")
    videos = {"synthetic": synthetic_video}
    run_pipeline(videos, cfg, ["probe", "media", "shots"])
    cache = Cache(cfg.paths.cache_root)
    # ASR needs Whisper weights, so store an empty ASR record (as a silent video would have)
    from vidauth.stages import stage_hash
    cache.put("synthetic", "asr", AsrResult(video_id="synthetic", model="fake", flags=AsrFlags(no_speech=True)),
              stage_hash("asr", cfg, source_fingerprint(synthetic_video)))
    s = run_pipeline(videos, cfg, ["segments", "keyframes"])
    assert all(v["failed"] == 0 for v in s.values()), s

    segs = cache.get("synthetic", "segments", SegmentResult)
    assert [(x.start, round(x.end)) for x in segs.segments] == [(0.0, 3), (3.0, 6), (6.0, 9)]
    kfs = cache.get("synthetic", "keyframes", KeyframeResult)
    # each scene is a static solid colour -> duplicates collapse to exactly one keyframe per segment
    assert [len(kfs.for_segment(x.segment_id)) for x in segs.segments] == [1, 1, 1]
    for seg in segs.segments:
        for kf in kfs.for_segment(seg.segment_id):
            assert seg.start <= kf.t < seg.end
            assert kf.path.endswith(".jpg")
