"""Typed configuration loaded from YAML (see configs/default.yaml)."""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field


class PathsConfig(BaseModel):
    video_dir: str = "data/raw/videos"
    cache_root: str = "data/cache"


class MediaConfig(BaseModel):
    proxy_height: int = 360
    proxy_crf: int = 28
    proxy_fps: Optional[float] = None
    audio_sample_rate: int = 16000
    video_exts: list[str] = Field(
        default_factory=lambda: [".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"]
    )


class ShotsConfig(BaseModel):
    detector: Literal["content", "adaptive"] = "content"
    threshold: float = 27.0
    adaptive_threshold: float = 3.0
    min_scene_len_s: float = 0.5


class AsrConfig(BaseModel):
    model_size: str = "small"
    device: str = "cuda"
    compute_type: str = "int8_float16"
    beam_size: int = 5
    vad_filter: bool = True
    vad_min_silence_ms: int = 500
    language: Optional[str] = None
    no_speech_threshold: float = 0.6
    logprob_threshold: float = -1.0
    min_speech_s: float = 1.0
    low_conf_threshold: float = 0.6
    model_dir: Optional[str] = None


class OcrConfig(BaseModel):
    backend: Literal["auto", "rapidocr", "onnxruntime"] = "auto"
    sample_fps: float = 1.0
    frame_height: int = 720
    min_score: float = 0.5
    min_chars: int = 2
    skip_diff: float = 2.0
    text_sim: float = 0.85
    max_gap_s: float = 2.0
    box_tol: float = 0.15
    min_obs: int = 1
    watermark_persistence: float = 0.8
    keep_frames: bool = False

class SegmentationConfig(BaseModel):
    min_len_s: float = 3.0       # shorter segments are merged into a neighbour
    max_len_s: float = 15.0      # longer segments are split (at speech pauses if possible)
    snap_tol_s: float = 0.4      # speech boundary within this of a shot cut snaps onto the cut
    min_pause_s: float = 0.5     # word gap that counts as a speech boundary
    split_window_frac: float = 0.25


class KeyframesConfig(BaseModel):
    candidate_fps: float = 2.0
    max_per_segment: int = 3
    dup_threshold: float = 4.0   # mean abs gray diff (0-255) below which frames count as duplicates
    height: int = 360
    edge_margin_s: float = 0.2   # ignore frames this close to a segment edge (transitions)


class CaptionsConfig(BaseModel):
    model: str = "qwen3-vl:4b-instruct-q4_K_M"
    num_ctx: int = 4096
    num_predict: int = 400
    timeout_s: int = 180
    keep_alive: str = "10m"
    max_retries: int = 1


class EmbeddingsConfig(BaseModel):
    text_model: str = "BAAI/bge-m3"
    image_model: str = "clip-ViT-B-32"
    device: str = "auto"         # auto | cuda | cpu
    batch_size: int = 16
    max_text_chars: int = 2000

class TriggerConfig(BaseModel):
    model: str = "qwen3.5:4b"
    endpoint: Literal["generate", "chat"] = "generate"
    think: bool = False
    temperature: float = 0.0
    num_ctx: int = 4096
    num_predict: int = 250
    timeout_s: int = 120
    keep_alive: str = "10m"
    max_retries: int = 1
    llm_mode: Literal["none", "candidates", "all"] = "candidates"
    llm_min_heuristic: float = 0.15
    context_chars: int = 300
    segment_chars: int = 1200
    alpha: float = 0.4
    threshold: float = 0.5
    max_triggers: int = 12
    min_triggers: int = 0
    visual_min_dist: float = 0.25
    topic_min_dist: float = 0.35
    disc_z_mid: float = 2.0
    disc_z_scale: float = 0.75
    weights: dict[str, float] = Field(default_factory=lambda: {
        "claim": 0.6, "onscreen": 0.5, "visual_discontinuity": 0.6,
        "topic_shift": 0.4, "watermark_change": 0.5})
    relative_cues: bool = True
    rel_z_mid: float = 1.0
    rel_z_scale: float = 0.75
    rel_min_raw: float = 0.25
    max_trigger_fraction: float = 0.15
    llm_max_per_video: int = 25
    provenance_slots: int = 3
    provenance_min_score: float = 0.3

class RuntimeConfig(BaseModel):
    unload_ollama_before_gpu_stages: bool = True
    ollama_url: str = "http://localhost:11434"
    ollama_models: list[str] = Field(default_factory=lambda: ["qwen3-vl:4b", "qwen3-vl:2b"])


class ClaimsConfig(BaseModel):
    min_chars: int = 8
    min_ocr_chars: int = 3


class RetrievalConfig(BaseModel):
    corpus_path: str = "data/evidence/documents.jsonl"
    top_k: int = 5
    max_query_chars: int = 1000


class RelationConfig(BaseModel):
    mode: Literal["none", "ollama"] = "none"
    model: str = "qwen3.5:4b"
    endpoint: Literal["generate", "chat"] = "generate"
    temperature: float = 0.0
    num_ctx: int = 4096
    num_predict: int = 250
    timeout_s: int = 120
    keep_alive: str = "10m"
    max_retries: int = 1
    max_per_video: int = 30


class AdjudicationConfig(BaseModel):
    relation_confidence: float = 0.65
    min_support_groups: int = 2
    min_refute_groups: int = 2


class Config(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    media: MediaConfig = Field(default_factory=MediaConfig)
    shots: ShotsConfig = Field(default_factory=ShotsConfig)
    asr: AsrConfig = Field(default_factory=AsrConfig)
    ocr: OcrConfig = Field(default_factory=OcrConfig)
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    keyframes: KeyframesConfig = Field(default_factory=KeyframesConfig)
    captions: CaptionsConfig = Field(default_factory=CaptionsConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    trigger: TriggerConfig = Field(default_factory=TriggerConfig)
    claims: ClaimsConfig = Field(default_factory=ClaimsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    relation: RelationConfig = Field(default_factory=RelationConfig)
    adjudication: AdjudicationConfig = Field(default_factory=AdjudicationConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)


def load_config(path: str | Path | None = None) -> Config:
    """Load a YAML config; missing keys fall back to the defaults above."""
    if path is None:
        return Config()
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Config.model_validate(data)
