"""Pydantic records written to the cache. These are the Step-3 interface
that later stages (triggering, claims, retrieval) read from."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator
# ----------------------------------------------------------------- video I/O
class VideoMeta(BaseModel):
    video_id: str
    path: str
    sha256: str
    size_bytes: int
    duration_s: float
    fps: float
    width: int   # display orientation (rotation metadata applied)
    height: int
    video_codec: Optional[str] = None
    has_audio: bool
    audio_codec: Optional[str] = None
    audio_sample_rate: Optional[int] = None


class MediaResult(BaseModel):
    video_id: str
    proxy: str                     # path to low-res proxy (no audio)
    proxy_height: int
    audio: Optional[str] = None    # 16 kHz mono wav, None if the video has no audio


# --------------------------------------------------------------------- shots
class Shot(BaseModel):
    idx: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


class ShotResult(BaseModel):
    video_id: str
    detector: str
    shots: list[Shot]

    @property
    def n_shots(self) -> int:
        return len(self.shots)

    @property
    def cuts(self) -> list[float]:
        """Cut times (start of every shot except the first)."""
        return [s.start for s in self.shots[1:]]


# ----------------------------------------------------------------------- ASR
class Word(BaseModel):
    w: str
    t0: float
    t1: float
    p: float  # word probability


class AsrSegment(BaseModel):
    idx: int
    start: float
    end: float
    text: str
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    words: list[Word] = Field(default_factory=list)


class AsrFlags(BaseModel):
    no_audio: bool = False   # file has no audio stream
    no_speech: bool = False  # audio exists but (almost) no speech detected
    low_conf: bool = False   # speech detected but mean word confidence is low


class AsrResult(BaseModel):
    video_id: str
    model: str
    language: Optional[str] = None
    language_probability: Optional[float] = None
    duration_s: float = 0.0
    speech_duration_s: float = 0.0
    mean_word_conf: Optional[float] = None
    flags: AsrFlags = Field(default_factory=AsrFlags)
    segments: list[AsrSegment] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments).strip()
    
    def words_in(self, t0: float, t1: float) -> list[Word]:
        """Words whose midpoint lies in [t0, t1)."""
        return [w for seg in self.segments for w in seg.words if t0 <= (w.t0 + w.t1) / 2 < t1]

    def text_in(self, t0: float, t1: float) -> str:
        """Transcript of [t0, t1): words are assigned by midpoint; segments
        without word timestamps fall back to overlap-by-midpoint."""
        parts: list[str] = []
        for seg in self.segments:
            if seg.words:
                # Whisper words carry their own leading space, so plain concatenation
                # reads naturally for Latin scripts and for Chinese alike.
                chunk = "".join(w.w for w in seg.words if t0 <= (w.t0 + w.t1) / 2 < t1)
            elif t0 <= (seg.start + seg.end) / 2 < t1:
                chunk = seg.text
            else:
                chunk = ""
            if chunk.strip():
                parts.append(chunk.strip())
        return " ".join(parts)


# ----------------------------------------------------------------------- OCR
class OcrTrack(BaseModel):
    """One piece of on-screen text, merged across consecutive sampled frames."""
    track_id: int
    text: str
    first_seen: float
    last_seen: float
    n_obs: int
    mean_score: float
    bbox: tuple[float, float, float, float]  # normalized x0, y0, x1, y1 (mean over obs)
    persistence: float                       # fraction of the video the text is visible
    tag: Literal["subtitle", "overlay", "watermark_candidate"]


class OcrResult(BaseModel):
    video_id: str
    engine: str
    sample_fps: float
    frames_sampled: int
    frames_with_text: int
    tracks: list[OcrTrack] = Field(default_factory=list)

    def tracks_in(self, t0: float, t1: float, include_watermarks: bool = False) -> list[OcrTrack]:
        """Tracks that overlap [t0, t1)."""
        out = []
        for tr in self.tracks:
            if tr.tag == "watermark_candidate" and not include_watermarks:
                continue
            if tr.first_seen < t1 and tr.last_seen > t0:
                out.append(tr)
        return out
# -------------------------------------------------------------- segmentation
class Segment(BaseModel):
    idx: int
    segment_id: str
    start: float
    end: float
    boundary_start: str  # start | cut | speech | cut+speech | split-speech | split-fixed
    boundary_end: str    # same vocabulary, or "end"

    @property
    def duration(self) -> float:
        return self.end - self.start


class SegmentResult(BaseModel):
    video_id: str
    segments: list[Segment]

    @property
    def boundaries(self) -> list[float]:
        """Internal boundaries (segment starts except the first)."""
        return [s.start for s in self.segments[1:]]


# ----------------------------------------------------------------- keyframes
class Keyframe(BaseModel):
    segment_id: str
    k: int
    t: float
    path: str


class KeyframeResult(BaseModel):
    video_id: str
    keyframes: list[Keyframe]

    def for_segment(self, segment_id: str) -> list[Keyframe]:
        return [k for k in self.keyframes if k.segment_id == segment_id]


# ------------------------------------------------------------------ captions
class FrameCaption(BaseModel):
    """Observation-only description of one frame (what a small VLM returns)."""
    description: str = ""
    setting: str = ""
    people: str = ""
    activity: str = ""
    objects: list[str] = Field(default_factory=list)
    visible_text: list[str] = Field(default_factory=list)
    uncertain: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data):
        """Small models sometimes return a list for a string field or vice versa."""
        if not isinstance(data, dict):
            return data
        out = {}
        for key in ("description", "setting", "people", "activity"):
            v = data.get(key)
            out[key] = ", ".join(map(str, v)) if isinstance(v, list) else ("" if v is None else str(v))
        for key in ("objects", "visible_text", "uncertain"):
            v = data.get(key)
            out[key] = [] if v is None else [str(x) for x in v] if isinstance(v, list) else [str(v)]
        return out


class CaptionItem(BaseModel):
    segment_id: str
    t: float
    path: str
    caption: Optional[FrameCaption] = None
    error: Optional[str] = None


class CaptionResult(BaseModel):
    video_id: str
    model: str
    prompt_version: str
    items: list[CaptionItem]


# ------------------------------------------------ assembled per-segment records
class OcrRef(BaseModel):
    text: str
    tag: str
    first_seen: float
    last_seen: float


class KeyframeRecord(BaseModel):
    t: float
    path: str
    caption: Optional[FrameCaption] = None


class SegmentFlags(BaseModel):
    no_audio: bool = False
    no_speech: bool = False
    low_asr_conf: bool = False
    no_ocr: bool = False
    no_captions: bool = False


class SegmentRecord(BaseModel):
    """Everything downstream stages need to know about one temporal segment."""
    segment_id: str
    idx: int
    start: float
    end: float
    boundary_start: str
    boundary_end: str
    asr_text: str = ""
    asr_conf: Optional[float] = None
    ocr: list[OcrRef] = Field(default_factory=list)          # subtitles + overlays
    watermarks: list[OcrRef] = Field(default_factory=list)   # persistent edge text, kept separately
    keyframes: list[KeyframeRecord] = Field(default_factory=list)
    flags: SegmentFlags = Field(default_factory=SegmentFlags)
    text_for_retrieval: str = ""


class VideoRecord(BaseModel):
    video_id: str
    duration_s: float
    width: int
    height: int
    language: Optional[str] = None
    provenance: dict[str, str] = Field(default_factory=dict)
    segments: list[SegmentRecord]


class EmbeddingsResult(BaseModel):
    video_id: str
    file: str                  # .npz with text, text_valid, image, image_segment_idx, image_t
    text_model: str
    image_model: str
    text_dim: int
    image_dim: int
    n_segments: int
    n_keyframes: int
    segment_ids: list[str]

# ------------------------------------------------------------------- trigger
CHECK_TYPES = ("claim", "context", "provenance", "identity")


class LlmTriggerOut(BaseModel):
    """Structured judgment returned by the local model for one segment."""
    needs_evidence: bool = False
    check_types: list[str] = Field(default_factory=list)   # subset of CHECK_TYPES
    statements: list[str] = Field(default_factory=list)    # checkable statements, verbatim or paraphrased
    confidence: float = 0.5                                # 0..1
    rationale: str = ""

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data):
        if not isinstance(data, dict):
            return data
        types = data.get("check_types") or []
        types = [types] if isinstance(types, str) else types
        statements = data.get("statements") or []
        statements = [statements] if isinstance(statements, str) else statements
        try:
            conf = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        needs = data.get("needs_evidence", False)
        if isinstance(needs, str):
            needs = needs.strip().lower() in ("true", "yes", "1")
        return {
            "needs_evidence": bool(needs),
            "check_types": [str(t).lower() for t in types if str(t).lower() in CHECK_TYPES],
            "statements": [str(s) for s in statements][:3],
            "confidence": min(1.0, max(0.0, conf)),
            "rationale": str(data.get("rationale") or "")[:300],
        }


class SegmentTrigger(BaseModel):
    segment_id: str
    idx: int
    start: float
    end: float
    cues: dict[str, float]
    heuristic_score: float
    llm: Optional[LlmTriggerOut] = None
    llm_error: Optional[str] = None
    score: float
    rank: int                       # 1 = most suspicious segment of the video
    triggered: bool
    check_types: list[str] = Field(default_factory=list)
    statements: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class TriggerResult(BaseModel):
    video_id: str
    segments: list[SegmentTrigger]

    @property
    def triggered_ids(self) -> list[str]:
        return [s.segment_id for s in self.segments if s.triggered]


class ClaimSource(BaseModel):
    source_id: str
    modality: Literal["speech", "on_screen_text"]
    start: float
    end: float
    text: str


class Claim(BaseModel):
    claim_id: str
    segment_id: str
    start: float
    end: float
    text: str
    check_type: str = "claim"
    sources: list[ClaimSource] = Field(min_length=1)
    extraction_method: Literal["heuristic"] = "heuristic"
    trigger_score: float = 0.5
    atomicity_verified: bool = False
    self_contained: Optional[bool] = None
    review_flags: list[str] = Field(default_factory=list)
    review_status: Literal["unreviewed", "reviewed"] = "unreviewed"


class ClaimResult(BaseModel):
    video_id: str
    claims: list[Claim] = Field(default_factory=list)

    @property
    def claim_ids(self) -> list[str]:
        return [claim.claim_id for claim in self.claims]


class EvidenceDocument(BaseModel):
    doc_id: str
    text: str
    title: str = ""
    url: str = ""
    publisher: str = ""
    published_at: Optional[str] = None
    collected_at: Optional[str] = None
    source_type: str = ""
    language: Optional[str] = None
    license_note: str = ""
    source_group_id: Optional[str] = None


class RetrievedEvidence(BaseModel):
    doc_id: str
    rank: int
    score: float
    title: str = ""
    url: str = ""
    publisher: str = ""
    published_at: Optional[str] = None
    collected_at: Optional[str] = None
    source_type: str = ""
    license_note: str = ""
    source_group_id: Optional[str] = None
    content_sha256: str = ""
    excerpt: str


class ClaimRetrieval(BaseModel):
    claim_id: str
    query: str
    evidence: list[RetrievedEvidence] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    video_id: str
    corpus_sha256: Optional[str] = None
    n_documents: int
    claims: list[ClaimRetrieval] = Field(default_factory=list)


class EvidenceRelation(BaseModel):
    claim_id: str
    doc_id: str
    label: Literal["support", "refute", "irrelevant", "unknown"]
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""
    source_group_id: str
    duplicate_of: Optional[str] = None
    counts_as_independent: bool = False
    error: Optional[str] = None


class ClaimRelations(BaseModel):
    claim_id: str
    relations: list[EvidenceRelation] = Field(default_factory=list)
    independent_support_groups: list[str] = Field(default_factory=list)
    independent_refute_groups: list[str] = Field(default_factory=list)


class RelationResult(BaseModel):
    video_id: str
    model: str
    claims: list[ClaimRelations] = Field(default_factory=list)


class ClaimDecision(BaseModel):
    claim_id: str
    decision: Literal["supported", "refuted", "conflicted", "insufficient"]
    support_score: float = Field(ge=0.0, le=1.0)
    refute_score: float = Field(ge=0.0, le=1.0)
    raw_truth_score: float = Field(ge=0.0, le=1.0)
    supporting_groups: list[str] = Field(default_factory=list)
    refuting_groups: list[str] = Field(default_factory=list)
    rationale: str = ""


class AdjudicationResult(BaseModel):
    video_id: str
    claims: list[ClaimDecision] = Field(default_factory=list)


class CalibrationObservation(BaseModel):
    claim_id: str
    group_id: str
    raw_score: float = Field(ge=0.0, le=1.0)
    label: Literal[0, 1]
    split: Literal["dev", "test"]
    adjudicated: bool = False


class CalibrationArtifact(BaseModel):
    method: Literal["platt"] = "platt"
    intercept: float
    slope: float
    positive_threshold: Optional[float] = None
    negative_threshold: Optional[float] = None
    target_risk: float
    min_groups: int
    n_observations: int
    n_groups: int
    n_fit_groups: int
    n_policy_groups: int
    dev_data_sha256: str
    created_at: str


class SelectiveClaimDecision(BaseModel):
    claim_id: str
    probability: float = Field(ge=0.0, le=1.0)
    decision: Literal["positive", "negative", "abstain"]
    reason: str = ""


class AnnotatedSpan(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    label: str = "manipulated_content"
    notes: str = ""

    @model_validator(mode="after")
    def validate_interval(self):
        if self.end <= self.start:
            raise ValueError("annotation span end must be greater than start")
        return self


class EvaluationSample(BaseModel):
    video_id: str
    path: str
    sha256: str
    duration_s: float = Field(ge=0.0)
    source_group_id: Optional[str] = None
    dataset: str = ""
    label: Optional[Literal["authentic", "manipulated"]] = None
    manipulated_spans: list[AnnotatedSpan] = Field(default_factory=list)
    annotation_status: Literal["unreviewed", "annotated", "adjudicated"] = "unreviewed"
    annotation_source: str = ""
    rights_status: Literal["unknown", "cleared", "restricted"] = "unknown"
    original_source_url: str = ""
    split: Optional[Literal["train", "dev", "test"]] = None
    notes: str = ""

    @model_validator(mode="after")
    def validate_annotation(self):
        for span in self.manipulated_spans:
            if span.end > self.duration_s:
                raise ValueError(f"span end {span.end} exceeds video duration {self.duration_s}")
        if self.label == "authentic" and self.manipulated_spans:
            raise ValueError("authentic samples cannot have manipulated spans")
        if self.annotation_status != "unreviewed" and (self.label is None or not self.annotation_source):
            raise ValueError("reviewed samples require a label and annotation_source")
        if (self.annotation_status == "adjudicated" and self.label == "manipulated"
                and not self.manipulated_spans):
            raise ValueError("adjudicated manipulated samples require annotated spans")
        return self
