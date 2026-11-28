from vidauth.config import OcrConfig
from vidauth.ocr.engine import OcrBox
from vidauth.ocr.tracks import build_tracks, normalize_text

CFG = OcrConfig(sample_fps=1.0, max_gap_s=2.0)


def box(text, score=0.9, y=0.85):
    return OcrBox(text=text, score=score, box=(0.2, y - 0.04, 0.8, y + 0.04))


def test_normalize_ignores_case_space_punct():
    assert normalize_text("Hello,  World!") == normalize_text("hello world")


def test_consecutive_frames_merge_into_one_track():
    frames = [(0.0, [box("Hello world")]), (1.0, [box("Hello wor1d", 0.95)]), (2.0, [box("Hello world")])]
    tracks = build_tracks(frames, duration_s=10.0, cfg=CFG)
    assert len(tracks) == 1
    t = tracks[0]
    assert (t.first_seen, t.last_seen, t.n_obs) == (0.0, 3.0, 3)
    assert t.text == "Hello wor1d"  # highest-score observation represents the track
    assert t.tag == "subtitle"


def test_gap_splits_tracks_and_different_text_is_separate():
    frames = [(0.0, [box("Same text")]), (1.0, []), (2.0, []), (3.0, []), (4.0, [box("Same text")]),
              (5.0, [box("Totally different")])]
    tracks = build_tracks(frames, duration_s=10.0, cfg=CFG)
    assert [t.text for t in tracks] == ["Same text", "Same text", "Totally different"]


def test_persistent_edge_text_is_watermark_candidate():
    frames = [(float(i), [box("@creator", y=0.95)]) for i in range(10)]
    tracks = build_tracks(frames, duration_s=10.0, cfg=CFG)
    assert tracks[0].tag == "watermark_candidate"
