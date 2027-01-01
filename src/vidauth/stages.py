"""Pipeline stages with source- and dependency-aware cache hashes."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel

from .asr.transcribe import WhisperASR, empty_result, speech_boundaries
from .cache import Cache, params_hash, source_fingerprint
from .captions.caption import PROMPT_VERSION, caption_keyframes
from .captions.ollama_client import OllamaClient
from .config import Config
from .embeddings import backends as emb_backends
from .embeddings.embed import embed_video, load_embeddings
from .io.normalize import extract_audio, make_proxy
from .io.probe import probe_video
from .keyframes.select import select_keyframes
from .ocr.engine import OcrEngine
from .ocr.extract import run_ocr
from .records.assemble import assemble_video_record
from .schemas import (AdjudicationResult, AsrResult, CaptionResult, ClaimResult, EmbeddingsResult,
                      KeyframeResult, MediaResult, OcrResult, RelationResult, RetrievalResult,
                      SegmentResult, ShotResult, TriggerResult, VideoMeta, VideoRecord)
from .segmentation.segmenter import build_segments
from .shots.detect import detect_shots
from .claims.extract import extract_claims
from .retrieval.search import LocalEvidenceIndex, load_corpus, run_retrieval
from .retrieval.adjudicate import adjudicate_claim_relations
from .retrieval.relations import PROMPT_VERSION as RELATION_PROMPT_VERSION, classify_relations
from .trigger.decide import run_trigger
from .trigger.llm import PROMPT_VERSION as TRIGGER_PROMPT_VERSION

class Stage:
    name: str = ""
    deps: tuple[str, ...] = ()
    gpu: bool = False

    def own_params(self, cfg: Config) -> dict:
        return {}

    def setup(self, cfg: Config) -> Any:
        return None

    def teardown(self, ctx: Any) -> None:
        pass

    def run(self, ctx: Any, video_id: str, path: Path, cache: Cache, cfg: Config) -> BaseModel:
        raise NotImplementedError


class ProbeStage(Stage):
    name = "probe"

    def run(self, ctx, video_id, path, cache, cfg):
        return probe_video(path, video_id)


class MediaStage(Stage):
    name = "media"
    deps = ("probe",)

    def own_params(self, cfg):
        m = cfg.media
        return {"h": m.proxy_height, "crf": m.proxy_crf, "fps": m.proxy_fps, "sr": m.audio_sample_rate}

    def run(self, ctx, video_id, path, cache, cfg):
        meta = cache.require(video_id, "probe", VideoMeta)
        proxy = make_proxy(path, cache.artifact(video_id, "proxy.mp4"),
                           height=cfg.media.proxy_height, fps=cfg.media.proxy_fps, crf=cfg.media.proxy_crf)
        audio = None
        if meta.has_audio:
            audio = str(extract_audio(path, cache.artifact(video_id, "audio.wav"),
                                      cfg.media.audio_sample_rate))
        return MediaResult(video_id=video_id, proxy=str(proxy),
                           proxy_height=cfg.media.proxy_height, audio=audio)


class ShotsStage(Stage):
    name = "shots"
    deps = ("probe", "media")

    def own_params(self, cfg):
        return cfg.shots.model_dump()

    def run(self, ctx, video_id, path, cache, cfg):
        meta = cache.require(video_id, "probe", VideoMeta)
        media = cache.require(video_id, "media", MediaResult)
        return detect_shots(media.proxy, meta.duration_s, cfg.shots, video_id=video_id)


class AsrStage(Stage):
    name = "asr"
    deps = ("probe", "media")
    gpu = True

    def own_params(self, cfg):
        return cfg.asr.model_dump()

    def setup(self, cfg):
        asr = WhisperASR(cfg.asr)
        asr.load()  # load once per stage, not per video
        return asr

    def teardown(self, ctx):
        if ctx is not None:
            ctx.close()

    def run(self, ctx, video_id, path, cache, cfg):
        meta = cache.require(video_id, "probe", VideoMeta)
        media = cache.require(video_id, "media", MediaResult)
        if not media.audio:
            return empty_result(video_id, ctx.name, meta.duration_s, no_audio=True)
        return ctx.transcribe(media.audio, video_id, meta.duration_s)


class OcrStage(Stage):
    name = "ocr"
    deps = ("probe",)

    def own_params(self, cfg):
        return cfg.ocr.model_dump()

    def setup(self, cfg):
        engine = OcrEngine(cfg.ocr)
        engine.load()
        return engine

    def run(self, ctx, video_id, path, cache, cfg):
        meta = cache.require(video_id, "probe", VideoMeta)
        # OCR reads the ORIGINAL video (subtitles need resolution), not the proxy.
        return run_ocr(path, video_id, meta.duration_s, cache.video_dir(video_id), ctx, cfg.ocr)


class SegmentsStage(Stage):
    name = "segments"
    deps = ("probe", "shots", "asr")

    def own_params(self, cfg):
        return cfg.segmentation.model_dump()

    def run(self, ctx, video_id, path, cache, cfg):
        meta = cache.require(video_id, "probe", VideoMeta)
        shots = cache.require(video_id, "shots", ShotResult)
        asr = cache.require(video_id, "asr", AsrResult)
        points = speech_boundaries(asr, cfg.segmentation.min_pause_s)
        return build_segments(video_id, meta.duration_s, shots.cuts, points, cfg.segmentation)


class KeyframesStage(Stage):
    name = "keyframes"
    deps = ("media", "segments")

    def own_params(self, cfg):
        return cfg.keyframes.model_dump()

    def run(self, ctx, video_id, path, cache, cfg):
        media = cache.require(video_id, "media", MediaResult)
        segs = cache.require(video_id, "segments", SegmentResult)
        return select_keyframes(media.proxy, video_id, segs, cache.video_dir(video_id), cfg.keyframes)


class CaptionsStage(Stage):
    """Uses Ollama (qwen3-vl). Run after the non-Ollama GPU stages; the model is
    unloaded in teardown so the embedding stage gets the whole GPU."""
    name = "captions"
    deps = ("keyframes",)

    def own_params(self, cfg):
        return {**cfg.captions.model_dump(), "prompt": PROMPT_VERSION}

    def setup(self, cfg):
        client = OllamaClient(cfg.runtime.ollama_url, cfg.captions.timeout_s)
        client.health()
        client.ensure_model(cfg.captions.model)
        return SimpleNamespace(client=client, model=cfg.captions.model)

    def teardown(self, ctx):
        if ctx is not None:
            ctx.client.unload(ctx.model)

    def run(self, ctx, video_id, path, cache, cfg):
        kf = cache.require(video_id, "keyframes", KeyframeResult)
        return caption_keyframes(ctx.client, kf, video_id, cfg.captions)


class RecordsStage(Stage):
    name = "records"
    deps = ("probe", "segments", "asr", "ocr", "keyframes", "captions")

    def own_params(self, cfg):
        return {"v": 1, "low_conf": cfg.asr.low_conf_threshold}

    def run(self, ctx, video_id, path, cache, cfg):
        return assemble_video_record(
            cache.require(video_id, "probe", VideoMeta), cache.require(video_id, "segments", SegmentResult),
            cache.require(video_id, "asr", AsrResult), cache.require(video_id, "ocr", OcrResult),
            cache.require(video_id, "keyframes", KeyframeResult),
            cache.require(video_id, "captions", CaptionResult), cfg)


class EmbeddingsStage(Stage):
    name = "embeddings"
    deps = ("records",)
    gpu = True  # Ollama models are unloaded first

    def own_params(self, cfg):
        return cfg.embeddings.model_dump()

    def setup(self, cfg):
        return emb_backends.make_backends(cfg.embeddings)

    def teardown(self, ctx):
        if ctx is not None:
            for m in ctx:
                m.close()

    def run(self, ctx, video_id, path, cache, cfg):
        record = cache.require(video_id, "records", VideoRecord)
        text_model, image_model = ctx
        return embed_video(record, text_model, image_model, cache.artifact(video_id, "embeddings.npz"),
                           cfg.embeddings.text_model, cfg.embeddings.image_model)

class TriggerStage(Stage):
    """Segment-level evidence trigger. Uses Ollama only when trigger.llm_mode != 'none'."""
    name = "trigger"
    deps = ("records", "embeddings")

    def own_params(self, cfg):
        return {**cfg.trigger.model_dump(), "prompt": TRIGGER_PROMPT_VERSION}

    def setup(self, cfg):
        if cfg.trigger.llm_mode == "none":
            return SimpleNamespace(client=None, model=cfg.trigger.model)
        client = OllamaClient(cfg.runtime.ollama_url, cfg.trigger.timeout_s)
        client.health()
        client.ensure_model(cfg.trigger.model)
        return SimpleNamespace(client=client, model=cfg.trigger.model)

    def teardown(self, ctx):
        if ctx is not None and ctx.client is not None:
            ctx.client.unload(ctx.model)

    def run(self, ctx, video_id, path, cache, cfg):
        record = cache.require(video_id, "records", VideoRecord)
        emb_info = cache.require(video_id, "embeddings", EmbeddingsResult)
        emb = load_embeddings(emb_info.file)
        return run_trigger(record, emb, ctx.client, cfg.trigger)


class ClaimsStage(Stage):
    name = "claims"
    deps = ("records", "trigger")

    def own_params(self, cfg):
        return {**cfg.claims.model_dump(), "version": 2}

    def run(self, ctx, video_id, path, cache, cfg):
        record = cache.require(video_id, "records", VideoRecord)
        triggers = cache.require(video_id, "trigger", TriggerResult)
        return extract_claims(record, triggers, cfg.claims.min_chars, cfg.claims.min_ocr_chars)


class RetrievalStage(Stage):
    name = "retrieval"
    deps = ("claims",)

    def own_params(self, cfg):
        corpus = Path(cfg.retrieval.corpus_path)
        corpus_hash = source_fingerprint(corpus) if corpus.is_file() else None
        return {**cfg.retrieval.model_dump(), "corpus_sha256": corpus_hash, "version": 1}

    def setup(self, cfg):
        documents = load_corpus(cfg.retrieval.corpus_path)
        return LocalEvidenceIndex(documents)

    def teardown(self, ctx):
        if ctx is not None:
            ctx.close()

    def run(self, ctx, video_id, path, cache, cfg):
        claims = cache.require(video_id, "claims", ClaimResult)
        corpus = Path(cfg.retrieval.corpus_path)
        corpus_hash = source_fingerprint(corpus) if corpus.is_file() else None
        return run_retrieval(video_id, claims, ctx, cfg.retrieval, corpus_hash)


class RelationsStage(Stage):
    name = "relations"
    deps = ("retrieval",)

    def own_params(self, cfg):
        return {**cfg.relation.model_dump(), "prompt": RELATION_PROMPT_VERSION}

    def setup(self, cfg):
        if cfg.relation.mode == "none":
            return SimpleNamespace(client=None, model=cfg.relation.model)
        client = OllamaClient(cfg.runtime.ollama_url, cfg.relation.timeout_s)
        client.health()
        client.ensure_model(cfg.relation.model)
        return SimpleNamespace(client=client, model=cfg.relation.model)

    def teardown(self, ctx):
        if ctx is not None and ctx.client is not None:
            ctx.client.unload(ctx.model)

    def run(self, ctx, video_id, path, cache, cfg):
        retrieval = cache.require(video_id, "retrieval", RetrievalResult)
        return classify_relations(retrieval, cfg.relation, ctx.client)


class AdjudicationStage(Stage):
    name = "adjudication"
    deps = ("relations",)

    def own_params(self, cfg):
        return {**cfg.adjudication.model_dump(), "version": 1}

    def run(self, ctx, video_id, path, cache, cfg):
        relations = cache.require(video_id, "relations", RelationResult)
        return adjudicate_claim_relations(relations, cfg.adjudication)

STAGES: dict[str, Stage] = {s.name: s for s in (
    ProbeStage(), MediaStage(), ShotsStage(), AsrStage(), OcrStage(), SegmentsStage(),
    KeyframesStage(), CaptionsStage(), RecordsStage(), EmbeddingsStage(), TriggerStage(), ClaimsStage(),
    RetrievalStage(), RelationsStage(), AdjudicationStage())}
STAGE_ORDER = ["probe", "media", "shots", "asr", "ocr", "segments", "keyframes",
               "captions", "records", "embeddings", "trigger", "claims", "retrieval", "relations",
               "adjudication"]


def stage_hash(name: str, cfg: Config, source_hash: str | None = None) -> str:
    stage = STAGES[name]
    return params_hash({
        "stage": name,
        "params": stage.own_params(cfg),
        "source": source_hash if name == "probe" else None,
        "deps": [stage_hash(d, cfg, source_hash) for d in stage.deps],
    })
