# System design

## 1. Scope

`vidauth` is a local video-evidence pipeline. Steps 1–4 are implemented:

1. Video I/O and normalization.
2. Shots, ASR, OCR and temporal segmentation.
3. Keyframes, captions, typed segment records and embeddings.
4. Heuristic and optional model-based evidence triggering.

Claims, retrieval, evidence relationship classification, adjudication, calibration, abstention,
explanations and benchmark baselines are not implemented. This document distinguishes implemented
behavior from planned behavior.

## 2. Data model

The pipeline uses a file name stem as the video ID. Times are seconds on the original video timeline.

```text
video file
  -> probe
  -> proxy + audio
  -> shots + ASR
  -> OCR
  -> segments
  -> keyframes + captions
  -> segment records
  -> text/image embeddings
  -> trigger result
```

Pydantic models in `src/vidauth/schemas.py` define every cache record. `BaseModel.model_validate`
provides a single validation boundary before downstream code consumes a record.

## 3. Execution framework

### 3.1 Stage

`src/vidauth/stages.py` contains stage classes with:

- `name`: cache record name.
- `deps`: upstream stage names.
- `gpu`: whether the scheduler should unload Ollama before setup.
- `own_params`: configuration values that affect output.
- `setup` / `teardown`: one-time resource loading for the stage.
- `run`: one video in, Pydantic result out.

New stages should follow this pattern and register both in `STAGES` and `STAGE_ORDER`.

### 3.2 Scheduler

`src/vidauth/scheduler.py` uses a stage-major loop: finish one stage for every video before starting
the next. This loads each GPU model once per stage and keeps GPU memory predictable.

For each video, exceptions are logged to `data/cache/_errors.jsonl` and processing continues. Three
identical consecutive exceptions abort the stage, while completed videos remain cached.

### 3.3 Cache

`src/vidauth/cache.py` writes:

```json
{
  "stage": "shots",
  "params_hash": "12-character hash",
  "created_at": "UTC timestamp",
  "data": {}
}
```

The parameter hash includes the stage parameters and hashes of all dependencies. Cache writes use a
temporary file and `os.replace`, preventing partial JSON writes. Corrupt JSON is treated as missing.

Binary artifacts use paths inside `data/cache/<video_id>/`. JSON records remain the index and metadata.

### 3.4 Configuration

`src/vidauth/config.py` loads `configs/default.yaml` into typed Pydantic sections. Missing values use
code defaults. The same configuration object is used by stage hash generation and execution.

## 4. Implemented modules

### 4.1 Video I/O

`io/probe.py` calls FFprobe and records duration, dimensions, codecs, audio presence and file hash.
Display width/height account for stored 90/270-degree rotation metadata.

`io/normalize.py` creates an H.264 proxy and 16 kHz mono WAV. The proxy never increases source
resolution. `io/frames.py` provides FFmpeg-based frame extraction and OpenCV decoding for Windows
paths that are not ASCII-safe.

### 4.2 Shots

`shots/detect.py` wraps PySceneDetect. `ContentDetector` is the default; `AdaptiveDetector` is available
for fast motion. The result is clamped and made contiguous so it covers `[0, duration]`.

### 4.3 ASR

`asr/transcribe.py` wraps faster-whisper. Audio is decoded through a 16 kHz float32 array, avoiding
an observed faster-whisper/PyAV decoder incompatibility.

The stage:

- enables word timestamps and VAD;
- sets no-audio, no-speech and low-confidence flags;
- filters high no-speech probability combined with poor average log probability;
- falls back from CUDA to CPU for known GPU/CUDA/CuBLAS errors;
- derives pause boundaries from word gaps.

### 4.4 OCR

`ocr/engine.py` wraps RapidOCR. `ocr/extract.py` samples the original video at 1 fps to preserve
subtitle resolution and skips near-duplicate frames with a grayscale signature.

`ocr/tracks.py` merges detections by normalized text similarity and normalized bounding-box proximity.
Tracks receive:

- `subtitle` for text in the lower third;
- `overlay` for other visible text;
- `watermark_candidate` for persistent edge text.

These tags are heuristic and require manual inspection.

### 4.5 Segmentation

`segmentation/segmenter.py` combines shot cuts and ASR pause boundaries. A cut and nearby pause are
merged into `cut+speech`; short segments are merged; long segments are split at pauses or fixed
windows.

The default 3–15 second limits guarantee bounded segments but may be expensive for long videos.
`segmentation/eval.py` supplies boundary F1 and span containment helpers.

### 4.6 Keyframes

`keyframes/select.py` samples the proxy at 2 fps and selects at most three diverse frames per segment.
Farthest-point selection uses 32×18 grayscale signatures and a duplicate threshold. Static segments
normally produce fewer keyframes.

### 4.7 Captions

`captions/ollama_client.py` is a stdlib Ollama client supporting `/api/generate` and `/api/chat`.
It rejects unreachable servers but allows frame-level caption errors to be recorded.

`captions/caption.py` sends one keyframe per request and asks for observation-only fields:
description, setting, people, activity, objects, visible text and uncertainty. It does not ask the
model to judge authenticity or infer identity.

`captions/check.py` provides `vidauth check-model` to test JSON behavior and model latency.

### 4.8 Records

`records/assemble.py` combines ASR words, OCR tracks, keyframes and captions into a
`SegmentRecord`. It adds modality flags and builds `text_for_retrieval` as a label-prefixed string:

```text
Speech: ...
On-screen text: ...
Visual: ...
```

Watermarks remain separate from normal OCR text.

### 4.9 Embeddings

`embeddings/backends.py` defines text and image backend protocols. `embeddings/embed.py` writes float16
vectors and validity masks to `embeddings.npz`.

Text vectors represent segment retrieval text; image vectors represent keyframes. The trigger uses
adjacent segment cosine distance as one discontinuity cue.

### 4.10 Trigger

`trigger/cues.py` computes:

- claim density from event words, years, numbers and named entities;
- informative on-screen text;
- visual discontinuity between adjacent image-vector means;
- topic shift between adjacent text-vector means;
- watermark/Jaccard changes.

Robust median/MAD normalization keeps visual and topic thresholds relative to each video.

`trigger/llm.py` asks a text-only Ollama model to output evidence type, statements, confidence and
rationale. `trigger/decide.py` combines cues using noisy-OR, optionally blends the LLM probability,
ranks every segment, applies a threshold and caps the count per video.

Structural cues reserve trigger slots so text-heavy segments do not crowd out source-change signals.
Zero triggers is a valid result.

## 5. Stage dependency table

| Stage | Dependencies | Primary resource | State |
|---|---|---|---|
| probe | — | CPU, FFprobe | implemented |
| media | probe | CPU, FFmpeg | implemented |
| shots | probe, media | CPU | implemented |
| asr | probe, media | GPU/CPU Whisper | implemented |
| ocr | probe | CPU RapidOCR | implemented |
| segments | probe, shots, asr | CPU | implemented |
| keyframes | media, segments | CPU | implemented |
| captions | keyframes | Ollama VLM | implemented |
| records | probe, segments, ASR, OCR, keyframes, captions | CPU | implemented |
| embeddings | records | local embedding models | implemented |
| trigger | records, embeddings | CPU + optional Ollama | implemented |

## 6. Planned stages

The following stages have schemas or design references only:

- **5 claim generation:** convert triggered segments into atomic, self-contained claims.
- **6 retrieval:** search text sources and source videos, cache results and retain provenance.
- **7 relation classification:** label evidence as supporting, refuting or irrelevant.
- **8 adjudication:** weigh directness, independence, source quality and recency.
- **9 sufficiency:** evaluate completeness and conflicts.
- **10 calibration:** tune confidence on development data and abstain below the risk-coverage threshold.
- **11 explanation:** cite the evidence and local segment intervals.
- **12 integration:** run the complete judgment pipeline with cache and logging.
- **13–16:** baselines, metrics, ablations and write-up.

Retrieval rank is not evidence. Search popularity or source volume must not increase the claim's
probability.

## 7. CLI and inspection

- `vidauth run`: stage-major execution.
- `vidauth status`: done/stale/missing records and unresolved errors.
- `vidauth report`: modality coverage.
- `vidauth check-model`: Ollama JSON behavior.
- `vidauth triggers`: top-ranked segments for one video.

`trigger_summary.py`, `make_review_sheet.py` and `eval_review_sheet.py` support trigger sanity checks
and blind human review.

## 8. Testing

Current tests cover:

- ASR filtering, word/segment helpers and GPU fallback classification;
- cache writes and parameter hashes;
- OCR engine and track merging;
- segmentation boundaries and randomized properties;
- keyframe diversity;
- synthetic pipeline I/O;
- caption JSON parsing;
- record assembly and embedding shape;
- trigger cue, fusion and metric functions;
- status formatting.

Tests use stand-in models and a fake Ollama server. They validate data flow and pure logic, not real
model quality.

## 9. Design choices

| Choice | Reason |
|---|---|
| Stage-major execution | One heavy resource resident at a time; easy resume |
| Hash-validated JSON cache | Exact invalidation and inspectable artifacts |
| Pydantic records | Validation at stage boundaries |
| Original video for OCR | Subtitle resolution requires more detail than the proxy |
| One image per caption call | Predictable memory use for small VLMs |
| Observation-only captions | Separate visible facts from interpretation |
| Cues plus optional LLM | Preserve structural forgeries and bound model calls |
| No default judgment | Evidence retrieval and adjudication are incomplete |

## 10. Known limitations

- Prompt and cue thresholds are tuned on little or no human-labeled development data.
- OCR and cue coverage are stronger in English than other languages.
- Long benchmark videos create many segments and caption calls.
- 4B local models may ignore schemas or produce unstable JSON.
- The cache stores model output but does not by itself verify model or source correctness.
- The trigger is not calibrated.
- The benchmark lacks authentic negatives and segment-level labels.
- EVID-Bench source distribution and license terms must be respected.
