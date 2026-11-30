from conftest import needs_ffmpeg
from vidauth.cache import Cache
from vidauth.config import Config
from vidauth.scheduler import run_pipeline
from vidauth.status import build_status, format_status


@needs_ffmpeg
def test_status_shows_done_missing_and_stale(synthetic_video, tmp_path):
    cfg = Config()
    cfg.paths.cache_root = str(tmp_path / "cache")
    run_pipeline({"synthetic": synthetic_video}, cfg, ["probe", "media", "shots"])
    cache = Cache(cfg.paths.cache_root)
    cache.log_error("synthetic", "ocr", "RapidOCR could not be imported")
    cache.log_error("synthetic", "probe", "old failure that has since been fixed")
    st = build_status(cache, cfg)
    row = st["videos"][0]
    assert (row["probe"], row["shots"], row["asr"], row["ocr"]) == ("ok", "ok", "missing", "missing")
    assert row["n_shots"] == 3 and abs(row["duration_s"] - 9.0) < 0.3
    assert st["stages_done"]["probe"] == 1 and st["errors"]["ocr"]["count"] == 1
    assert "probe" not in st["errors"]            # resolved: probe is ok now, so its old error is hidden
    cfg.shots.threshold = 10.0                                  # config change -> shots becomes stale
    assert build_status(cache, cfg)["videos"][0]["shots"] == "stale"
    text = format_status(st)
    assert "synthetic" in text and "errors [ocr] x1" in text