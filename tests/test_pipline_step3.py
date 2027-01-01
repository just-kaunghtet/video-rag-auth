"""End to end: segments -> keyframes -> captions (fake Ollama) -> records -> embeddings (fake models)."""
import pytest

from conftest import needs_ffmpeg
from fake_ollama import FakeOllama
from test_records_embeddings import FakeImage, FakeText
from vidauth.cache import Cache, source_fingerprint
from vidauth.config import Config
from vidauth.embeddings import backends
from vidauth.records.load import load_segment_embeddings, load_video_record
from vidauth.scheduler import run_pipeline
from vidauth.schemas import AsrFlags, AsrResult, AsrSegment, CaptionResult, EmbeddingsResult, Word
from vidauth.stages import CaptionsStage, stage_hash


@needs_ffmpeg
def test_full_step3_pipeline(synthetic_video, tmp_path, monkeypatch):
    monkeypatch.setattr(backends, "make_backends", lambda cfg: (FakeText(), FakeImage()))
    videos = {"synthetic": synthetic_video}
    with FakeOllama() as srv:
        cfg = Config()
        cfg.paths.cache_root = str(tmp_path / "cache")
        cfg.runtime.ollama_url = srv.url

        run_pipeline(videos, cfg, ["probe", "media", "shots", "ocr"])
        cache = Cache(cfg.paths.cache_root)
        words = [Word(w=" breaking", t0=0.5, t1=1.0, p=0.9), Word(w=" news", t0=1.1, t1=1.6, p=0.9)]
        cache.put("synthetic", "asr", AsrResult(
            video_id="synthetic", model="fake", language="en", flags=AsrFlags(),
            segments=[AsrSegment(idx=0, start=0.5, end=1.6, text="breaking news", words=words)]),
            stage_hash("asr", cfg, source_fingerprint(synthetic_video)))

        summary = run_pipeline(videos, cfg, ["segments", "keyframes", "captions", "records", "embeddings"])
        assert all(v["failed"] == 0 for v in summary.values()), summary

        rec = load_video_record(cache, "synthetic")
        assert [s.segment_id for s in rec.segments] == ["synthetic_s000", "synthetic_s001", "synthetic_s002"]
        s0 = rec.segments[0]
        assert s0.asr_text == "breaking news" and not s0.flags.no_speech
        assert any("HELLO" in o.text.upper() for o in s0.ocr)                 # OCR from the burned-in caption
        assert s0.keyframes and s0.keyframes[0].caption.description.startswith("A person")
        assert rec.segments[2].flags.no_speech and rec.segments[2].flags.no_ocr
        assert "Visual:" in s0.text_for_retrieval and "Speech: breaking news" in s0.text_for_retrieval

        caps = cache.get("synthetic", "captions", CaptionResult)
        assert len(caps.items) == 3 and all(i.error is None for i in caps.items)
        assert len(srv.chat_requests) == 3                       # one call per keyframe, nothing more
        # caption model is unloaded after the stage and again before the GPU embedding stage
        assert srv.unloaded.count("qwen3-vl:4b-instruct-q4_K_M") >= 2

        emb = cache.get("synthetic", "embeddings", EmbeddingsResult)
        z = load_segment_embeddings(cache, "synthetic")
        assert emb.n_segments == 3 and z["text"].shape == (3, 4) and z["image"].shape[0] == 3
        # segment 2 has no speech and no OCR, but its caption still gives it retrieval text
        t2 = rec.segments[2].text_for_retrieval
        assert "Visual:" in t2 and "Speech:" not in t2
        assert z["text_valid"].tolist() == [True, True, True]

        again = run_pipeline(videos, cfg, ["segments", "keyframes", "captions", "records", "embeddings"])
        assert all(v["done"] == 0 and v["skipped"] == 1 for v in again.values())
        n_calls = len(srv.chat_requests)

        # changing a caption parameter invalidates captions and everything downstream, not upstream
        cfg.captions.num_predict = 300
        third = run_pipeline(videos, cfg, ["segments", "keyframes", "captions", "records", "embeddings"])
        assert third["segments"]["done"] == 0 and third["keyframes"]["done"] == 0
        assert third["captions"]["done"] == 1 and third["records"]["done"] == 1 and third["embeddings"]["done"] == 1
        assert len(srv.chat_requests) == n_calls + 3


@needs_ffmpeg
def test_captions_stage_fails_clearly_when_model_missing(synthetic_video, tmp_path):
    with FakeOllama(models=["other:model"]) as srv:
        cfg = Config()
        cfg.paths.cache_root = str(tmp_path / "cache")
        cfg.runtime.ollama_url = srv.url
        with pytest.raises(Exception, match="ollama pull"):
            CaptionsStage().setup(cfg)
