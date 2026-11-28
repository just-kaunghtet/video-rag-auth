"""End-to-end test of probe -> media -> shots -> ocr on a synthetic video
(ASR is exercised by unit tests only, so no Whisper download is needed)."""
import pytest

from conftest import needs_ffmpeg
from vidauth.cache import Cache
from vidauth.config import Config
from vidauth.io.probe import probe_video
from vidauth.scheduler import run_pipeline
from vidauth.schemas import MediaResult, OcrResult, ShotResult


@needs_ffmpeg
def test_probe(synthetic_video, silent_video):
    m = probe_video(synthetic_video)
    assert (m.width, m.height) == (640, 360)
    assert abs(m.duration_s - 9.0) < 0.3 and m.has_audio and len(m.sha256) == 64
    assert not probe_video(silent_video).has_audio


@needs_ffmpeg
def test_pipeline_shots_and_ocr(synthetic_video, tmp_path):
    cfg = Config()
    cfg.paths.cache_root = str(tmp_path / "cache")
    summary = run_pipeline({"synthetic": synthetic_video}, cfg, ["probe", "media", "shots", "ocr"])
    assert all(v["failed"] == 0 for v in summary.values()), summary

    cache = Cache(cfg.paths.cache_root)
    shots = cache.get("synthetic", "shots", ShotResult)
    assert shots.n_shots == 3
    assert [round(c) for c in shots.cuts] == [3, 6]
    assert shots.shots[0].start == 0 and abs(shots.shots[-1].end - 9.0) < 0.3

    media = cache.get("synthetic", "media", MediaResult)
    assert media.audio and media.proxy

    ocr = cache.get("synthetic", "ocr", OcrResult)
    texts = " | ".join(t.text.upper() for t in ocr.tracks)
    assert "HELLO" in texts and "SECOND" in texts, texts
    first = min(ocr.tracks, key=lambda t: t.first_seen)
    assert first.first_seen == 0.0 and first.tag in ("subtitle", "overlay")

    # second run is a no-op (everything cached), --force recomputes
    again = run_pipeline({"synthetic": synthetic_video}, cfg, ["probe", "media", "shots", "ocr"])
    assert all(v["done"] == 0 and v["skipped"] == 1 for v in again.values())


@needs_ffmpeg
def test_param_change_invalidates_downstream(synthetic_video, tmp_path):
    cfg = Config()
    cfg.paths.cache_root = str(tmp_path / "cache")
    run_pipeline({"synthetic": synthetic_video}, cfg, ["probe", "media", "shots"])
    cfg.media.proxy_height = 240  # upstream change -> media AND shots must rerun
    s = run_pipeline({"synthetic": synthetic_video}, cfg, ["probe", "media", "shots"])
    assert s["probe"]["done"] == 0 and s["media"]["done"] == 1 and s["shots"]["done"] == 1
