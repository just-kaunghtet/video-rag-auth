# vidauth

Local, low-VRAM research code for **authenticating claims in short-form videos** with
retrieval-augmented reasoning. The system splits a video into segments, decides which segments
need outside evidence, retrieves and classifies that evidence, and either gives a calibrated
judgment with an explanation or **abstains** when the evidence is insufficient.

Everything is designed to run on a single laptop GPU (target: RTX 4050, 6 GB VRAM, 16 GB RAM)
with [Ollama](https://ollama.com) for the language/vision models, and no cloud API keys.

> **Project status: Steps 1 and 2 are complete. Steps 3 onward are planned.**
> The repository also contains draft code for Steps 3 and 4 (the `keyframes`, `captions`,
> `records`, `embeddings` and `trigger` stages). It has only been exercised with stand-in models
> and is **not validated** on real data, so treat it as planned work that may change.

## Status

| Step | Component | Status |
|---|---|---|
| 1 | Data and video I/O: video discovery, probing, normalisation, typed cache | **Done** |
| 2 | Video structuring: shot detection, ASR, OCR, hybrid temporal segmentation | **Done** |
| 3 | Per-segment multimodal records: keyframes, captions, aligned records, embeddings | Planned |
| 4 | Segment-level evidence triggering | Planned |
| 5 | Verifiable claim generation | Planned |
| 6 | Text and visual retrieval | Planned |
| 7 | Evidence relationship classification | Planned |
| 8 | Provenance-aware adjudication | Planned |
| 9 | Evidence sufficiency and conflict assessment | Planned |
| 10 | Calibration and abstention | Planned |
| 11 | Explanation generation | Planned |
| 12 | End-to-end integration | Planned |
| 13 | Baselines (video-only, whole-video retrieval, iterative search) | Planned |
| 14 | Evaluation metrics | Planned |
| 15 | Ablations | Planned |
| 16 | Error analysis and write-up | Planned |

## Pipeline overview

```mermaid
flowchart TD
    A[Input short video] --> B[Step 1: probe + normalise]
    B --> C[Step 2: shots + ASR + OCR]
    C --> D[Step 2: hybrid segmentation]
    D --> E[Step 3: keyframes, captions, records, embeddings]
    E --> F{Step 4: does the segment need external evidence?}
    F -- no --> M[Keep as non-triggered segment]
    F -- yes --> G[Step 5: verifiable claim]
    G --> H[Step 6: text + visual retrieval]
    H --> I[Step 7: support / refute / irrelevant]
    I --> J[Step 8: provenance-aware adjudication]
    J --> K[Step 9: sufficiency + conflict]
    K --> L{Reliable decision possible?}
    L -- yes --> N[Step 10: calibrated video-level judgment]
    L -- no --> O[Step 10: abstain, insufficient evidence]
    M --> P[Step 11: explanation with evidence]
    N --> P
    O --> P
```

### Step 1: Data and video I/O (done)
Discovers videos in a folder (video id = file name without extension) and prepares them for
every later stage.
- `probe`: ffprobe metadata (duration, fps, display orientation, audio presence, SHA-256).
- `media`: a low-resolution H.264 proxy (default 360p, no audio) and 16 kHz mono WAV audio.
- Typed, hash-validated cache: every record stores the parameters and upstream stages that
  produced it, so a config change recomputes exactly what it affects.

### Step 2: Video structuring (done)
- `shots`: shot-boundary detection with PySceneDetect on the proxy.
- `asr`: faster-whisper with word timestamps and VAD, hallucination filtering, per-video flags
  (`no_audio`, `no_speech`, `low_conf`), and automatic CPU fallback if the GPU fails.
- `ocr`: RapidOCR at 1 fps on the original video, near-duplicate frame skipping, detections merged
  into text tracks tagged `subtitle`, `overlay` or `watermark_candidate`.
- `segments`: hybrid segmentation. Shot cuts and speech boundaries are merged (speech within 0.4 s
  of a cut snaps onto the cut), segments shorter than 3 s are merged into a neighbour, and
  segments longer than 15 s are split at speech pauses or into equal windows. Output is
  contiguous, non-overlapping and covers the whole video.

### Step 3: Per-segment multimodal records (planned)
Keyframe selection (visually distinct, de-duplicated), observation-only frame captions from a
local vision-language model with a JSON schema, one assembled record per segment (speech, on-screen
text, captions, quality flags), and text/image embeddings for retrieval and discontinuity cues.

### Step 4: Segment-level evidence triggering (planned)
Decides which segments need outside evidence and what kind (claim, context, provenance, identity).
Combines cheap cues (checkable-claim density, informative on-screen text, visual and topic
discontinuity between neighbouring segments, watermark changes) with a text-only model judgment.
Structural edits such as omission or splicing contain no checkable statement, so the trigger must
not rely on claims alone.

### Step 5: Claim generation (planned)
Turns each triggered segment into atomic, self-contained, verifiable claims (resolving references
using neighbouring segments) and keeps a link from every claim back to its segment.

### Step 6: Retrieval (planned)
Text retrieval (web/document search) and visual retrieval (searching for source videos by keyframes
and claims) with caching, result fusion and full provenance metadata. Retrieval rank is never
treated as evidence of truth.

### Step 7: Evidence relationship classification (planned)
Labels each retrieved item against its claim as supporting, refuting or irrelevant, evaluated
separately before being wired into the pipeline.

### Step 8: Provenance-aware adjudication (planned)
Weighs evidence by source reliability, independence, recency and directness, and detects duplicate
or circular sourcing so that copies of one source do not count as independent support.

### Step 9: Sufficiency and conflict assessment (planned)
Scores whether the collected evidence is enough and whether it is contradictory.

### Step 10: Calibration and abstention (planned)
Calibrates confidence on a development split and abstains below a threshold; selected from the
risk-coverage curve.

### Step 11: Explanation generation (planned)
Produces the final explanation from the judgment, cited evidence and localised segments. Every
statement must trace back to retrieved evidence.

### Step 12: End-to-end integration (planned)
Wires everything together with caching, batching, error handling and per-stage latency/cost
logging.

### Steps 13-16: Evaluation (planned)
- **13. Baselines:** video-only model; whole-video retrieval; iterative external search, all on the
  same backbone and budget.
- **14. Metrics:** classification, retrieval, temporal localisation, calibration/reliability,
  efficiency.
- **15. Ablations:** trigger gate, segment-level vs whole-video retrieval, provenance weighting,
  abstention.
- **16. Error analysis and write-up.**

## Requirements

- Python 3.10-3.12
- [FFmpeg](https://ffmpeg.org) (`ffmpeg` and `ffprobe` on `PATH`)
- Optional NVIDIA GPU for Whisper (about 1-2 GB VRAM for the `small`/`medium` models); everything
  in Steps 1-2 also runs on CPU, only more slowly
- Ollama, only for the planned/draft stages

## Install

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[dev]"
python -m pip install rapidocr onnxruntime
python -m pip install -U av faster-whisper
```

FFmpeg: `winget install Gyan.FFmpeg` (Windows) or `apt install ffmpeg` (Ubuntu); reopen the terminal
afterwards.

GPU Whisper on Windows may need the CUDA 12 runtime libraries
(`pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"` and add their `bin` folders to `PATH`).
If the GPU fails, ASR falls back to CPU automatically.

## Quick start (Steps 1-2)

```bash
# put videos in data/raw/videos/
vidauth run --stages probe media shots asr ocr segments --limit 3
vidauth status
```

| Command | What it does |
|---|---|
| `vidauth run --stages ... [--limit N] [--ids a b] [--force]` | Run stages for all videos, stage by stage |
| `vidauth status` | Per-video stage completion, duration, shot and segment counts, recent errors |
| `vidauth report` | Coverage summary (audio, speech, OCR, segments) |

Stages run one at a time over all videos so only one heavy model is resident. Finished work is
cached, so an interrupted run continues where it stopped. Failures are logged to
`data/cache/_errors.jsonl` without stopping the batch, and a stage aborts after three identical
consecutive failures.

## Configuration (`configs/default.yaml`)

| Section | Key defaults |
|---|---|
| `media` | `proxy_height: 360`, `audio_sample_rate: 16000` |
| `shots` | `detector: content`, `threshold: 27.0`, `min_scene_len_s: 0.5` |
| `asr` | `model_size: small`, `device: cuda`, `compute_type: int8_float16`, `vad_filter: true` |
| `ocr` | `sample_fps: 1.0`, `frame_height: 720`, `min_score: 0.5`, `backend: auto` |
| `segmentation` | `min_len_s: 3.0`, `max_len_s: 15.0`, `snap_tol_s: 0.4`, `min_pause_s: 0.5` |

Changing a value invalidates that stage and everything downstream of it.

## Outputs (`data/cache/<video_id>/`)

| File | Content |
|---|---|
| `probe.json` | Duration, fps, display size, audio presence, SHA-256 |
| `media.json`, `proxy.mp4`, `audio.wav` | Low-res proxy video and 16 kHz mono audio |
| `shots.json` | Contiguous shots; `cuts` = start of every shot except the first |
| `asr.json` | Segments with word timestamps and probabilities, language, flags |
| `ocr.json` | Text tracks: text, first/last seen, bounding box, persistence, tag |
| `segments.json` | Segments `{segment_id, start, end, boundary_start, boundary_end}` |

Helpers for downstream code: `AsrResult.text_in(t0, t1)`, `AsrResult.words_in(t0, t1)`,
`OcrResult.tracks_in(t0, t1)`, `ShotResult.cuts`, `SegmentResult.boundaries`,
`segmentation.eval.boundary_f1`, `segmentation.eval.span_containment`.

## Project structure

```
configs/default.yaml
scripts/run_pipeline.py
src/vidauth/
  config.py  schemas.py  cache.py  utils.py  stages.py  scheduler.py  report.py  status.py  cli.py
  io/            probe.py  normalize.py  frames.py
  shots/         detect.py
  asr/           transcribe.py
  ocr/           engine.py  extract.py  tracks.py
  segmentation/  segmenter.py  eval.py
  keyframes/ captions/ records/ embeddings/ trigger/     # draft code for Steps 3-4, not validated
tests/
```

## Model stack

Implemented (Steps 1-2): faster-whisper (ASR), RapidOCR (OCR, CPU), PySceneDetect (shots), FFmpeg.

Selected for later steps (planned): `qwen3.5:4b` through Ollama for captions and reasoning,
bge-m3 for text embeddings, CLIP (`clip-ViT-B-32`) for image embeddings, FAISS for indexing.
Qwen3.5 on Ollama has had a bug where JSON-schema output is ignored when thinking is disabled, so
the draft code calls `/api/generate`, parses leniently, and provides `vidauth check-model` to test
the model on your machine.

## Dataset

The main benchmark is **EVID-Bench** (arXiv 2606.04098): 222 manipulated videos across 9
manipulation types and 6 topics, labelled with 3-5 free-text forgery points per video and released
under CC BY-NC-SA 4.0 for non-commercial research. Authentic source videos are distributed as
YouTube IDs only. Obtain it from the authors' release and place the videos in `data/raw/videos/`.

Gaps relative to this project's goals (to be addressed in later steps):
- Every video is manipulated, so classification and abstention need authentic negatives (the source
  videos referenced by the manifest are the obvious candidates).
- There are no time-span annotations, so temporal localisation needs self-annotated spans on a subset.
- There are no segment-level "needs evidence" labels.
- 222 videos give limited statistical power for per-type results.

## Known limitations

- Only Steps 1-2 are validated; everything else is draft or planned.
- Videos in the benchmark can be minutes long, so the default 3-15 s segments may produce many
  segments per video; segment length is expected to need tuning.
- OCR tags (`subtitle`, `overlay`, `watermark_candidate`) are heuristics and should be checked on a sample.
- Speech and OCR are the only text sources until Step 3; audio can be missing or unreliable in
  edited videos.
- Results from the 4B local backbone are not comparable to published frontier-model numbers.

## Testing

```bash
pytest
```
Tests use a synthetic video and stand-in models, so they check plumbing and data flow, not model
quality. Behaviour with real Whisper, OCR and language models is validated by running the pipeline
on real videos and inspecting `vidauth status`.

## Reproducibility

- Every cache record stores the hash of its parameters and upstream stages.
- Model decoding uses temperature 0 by default; record model tags, Ollama version, context size and
  frame settings with every experiment.
- A cache replay fixes retrieval evidence, not model outputs unless the model, weights, prompt and
  decoding settings are also fixed.
- Experiments should be described as an adapted implementation, not an exact reproduction of any
  published benchmark pipeline.

## Responsible use

This is research code. Automated verdicts on real content can be wrong, especially for
AI-generated or non-English material, and must not be used for moderation or accusation without
human review.

## License and citation

License: _to be decided_.
If you use the EVID-Bench dataset, cite its authors (arXiv 2606.04098).