"""End-to-end test of probe -> media -> shots -> ocr on a synthetic video
(ASR is exercised by unit tests only, so no Whisper download is needed)."""
import shutil
import subprocess

import pytest

from conftest import needs_ffmpeg
from vidauth.cache import Cache, source_fingerprint
from vidauth.config import Config
from vidauth.io.probe import probe_video
from vidauth.scheduler import run_pipeline
from vidauth.schemas import (AsrFlags, AsrResult, ClaimResult, MediaResult, OcrResult,
                             SegmentResult, ShotResult)
from vidauth.stages import stage_hash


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


@needs_ffmpeg
def test_replacing_same_path_invalidates_source_dependent_stages(synthetic_video, tmp_path):
    cfg = Config()
    cfg.paths.cache_root = str(tmp_path / "cache")
    replacement = tmp_path / "synthetic.mp4"
    shutil.copyfile(synthetic_video, replacement)
    videos = {"synthetic": replacement}
    run_pipeline(videos, cfg, ["probe", "media"])

    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
        "color=c=blue:s=640x360:d=9:r=25", "-f", "lavfi", "-i",
        "sine=frequency=660:duration=9", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(replacement),
    ], check=True)
    rerun = run_pipeline(videos, cfg, ["probe", "media"])

    assert rerun["probe"]["done"] == 1
    assert rerun["media"]["done"] == 1


@needs_ffmpeg
def test_downstream_stage_rejects_missing_prerequisites(synthetic_video, tmp_path):
    cfg = Config()
    cfg.paths.cache_root = str(tmp_path / "cache")

    result = run_pipeline({"synthetic": synthetic_video}, cfg, ["claims"])

    assert result["claims"] == {"done": 0, "skipped": 0, "failed": 1}
    assert Cache(cfg.paths.cache_root).get("synthetic", "claims", ClaimResult) is None


@needs_ffmpeg
def test_downstream_stage_rejects_stale_prerequisites(synthetic_video, tmp_path):
    cfg = Config()
    cfg.paths.cache_root = str(tmp_path / "cache")
    videos = {"synthetic": synthetic_video}
    run_pipeline(videos, cfg, ["probe", "media", "shots"])
    source_hash = source_fingerprint(synthetic_video)
    Cache(cfg.paths.cache_root).put(
        "synthetic", "asr",
        AsrResult(video_id="synthetic", model="fake", flags=AsrFlags(no_speech=True)),
        stage_hash("asr", cfg, source_hash),
    )
    cfg.shots.threshold = 10.0

    result = run_pipeline(videos, cfg, ["segments"])

    assert result["segments"] == {"done": 0, "skipped": 0, "failed": 1}
    assert Cache(cfg.paths.cache_root).get("synthetic", "segments", SegmentResult) is None
