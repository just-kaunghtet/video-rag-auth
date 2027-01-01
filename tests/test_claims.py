from vidauth.claims.extract import extract_claims
from vidauth.schemas import OcrRef, SegmentFlags, SegmentRecord, SegmentTrigger, TriggerResult, VideoRecord


def test_extract_claims_preserves_provenance_and_splits_sentences():
    record = VideoRecord(
        video_id="video_001", duration_s=12, width=640, height=360,
        segments=[SegmentRecord(
            segment_id="video_001_s001", idx=0, start=2, end=8,
            boundary_start="cut", boundary_end="end",
            asr_text="Paris is the capital. It has two million people.",
        )],
    )
    triggers = TriggerResult(video_id="video_001", segments=[SegmentTrigger(
        segment_id="video_001_s001", idx=0, start=2, end=8,
        cues={"claim": 0.8}, heuristic_score=0.8, score=0.7,
        rank=1, triggered=True, check_types=["claim"],
    )])

    result = extract_claims(record, triggers)

    assert [claim.text for claim in result.claims] == [
        "Paris is the capital", "It has two million people"
    ]
    assert all(claim.segment_id == "video_001_s001" for claim in result.claims)
    assert all(claim.start == 2 and claim.end == 8 for claim in result.claims)
    assert result.claims[0].trigger_score == 0.7
    assert result.claims[0].sources[0].modality == "speech"
    assert result.claims[0].atomicity_verified is False
    assert result.claims[1].self_contained is False
    assert "context_dependent_reference" in result.claims[1].review_flags


def test_speech_and_ocr_remain_separate_and_keep_source_times():
    record = VideoRecord(
        video_id="video_003", duration_s=12, width=640, height=360,
        segments=[SegmentRecord(
            segment_id="video_003_s001", idx=0, start=2, end=8,
            boundary_start="cut", boundary_end="end",
            asr_text="Officials confirmed the bridge reopened.",
            ocr=[OcrRef(text="BRIDGE CLOSED", tag="overlay", first_seen=3, last_seen=5)],
            flags=SegmentFlags(low_asr_conf=True),
        )],
    )
    triggers = TriggerResult(video_id="video_003", segments=[SegmentTrigger(
        segment_id="video_003_s001", idx=0, start=2, end=8,
        cues={}, heuristic_score=0.6, score=0.6, rank=1, triggered=True,
    )])

    result = extract_claims(record, triggers)

    assert [claim.text for claim in result.claims] == [
        "Officials confirmed the bridge reopened", "BRIDGE CLOSED"
    ]
    assert result.claims[0].sources[0].modality == "speech"
    assert "low_asr_confidence" in result.claims[0].review_flags
    assert result.claims[1].sources[0].modality == "on_screen_text"
    assert (result.claims[1].start, result.claims[1].end) == (3, 5)
    assert "ocr_text_requires_verification" in result.claims[1].review_flags


def test_candidates_flag_possible_multiple_propositions():
    record = VideoRecord(
        video_id="video_004", duration_s=4, width=640, height=360,
        segments=[SegmentRecord(
            segment_id="video_004_s001", idx=0, start=0, end=4,
            boundary_start="start", boundary_end="end",
            asr_text="Officials closed the bridge and crews began repairs.",
        )],
    )
    triggers = TriggerResult(video_id="video_004", segments=[SegmentTrigger(
        segment_id="video_004_s001", idx=0, start=0, end=4, cues={},
        heuristic_score=0.5, score=0.5, rank=1, triggered=True,
    )])

    result = extract_claims(record, triggers)

    assert len(result.claims) == 1
    assert "possible_multiple_propositions" in result.claims[0].review_flags


def test_untriggered_segments_do_not_create_claims():
    record = VideoRecord(
        video_id="video_002", duration_s=4, width=640, height=360,
        segments=[SegmentRecord(
            segment_id="video_002_s001", idx=0, start=0, end=4,
            boundary_start="start", boundary_end="end",
            asr_text="A checkable statement.",
        )],
    )
    triggers = TriggerResult(video_id="video_002", segments=[SegmentTrigger(
        segment_id="video_002_s001", idx=0, start=0, end=4, cues={},
        heuristic_score=0.2, score=0.2, rank=1, triggered=False,
    )])

    assert extract_claims(record, triggers).claims == []
