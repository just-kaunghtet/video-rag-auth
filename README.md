# vidauth

Local, low-VRAM research code for authenticating claims in short-form videos with
retrieval-augmented reasoning. The implemented pipeline extracts a probe, proxy, shots, speech,
on-screen text, temporal segments, keyframes, frame observations, multimodal segment records,
embeddings and evidence-trigger scores. Stages 5–16 (claim generation, retrieval, adjudication,
abstention and final evaluation) are not implemented yet.

The project targets a single laptop GPU such as an RTX 4050 (6 GB VRAM) with 16 GB RAM. It uses
FFmpeg, faster-whisper, PySceneDetect and RapidOCR locally, and Ollama for optional caption and
trigger language-model calls.

<img src="/fig1_pipeline.png" alt="" style="display: inline-block; height: 1.25rem; width: auto; vertical-align: text-bottom; margin: 0 0.25rem;" />

## Current status

| Step | Component | Status |
|---|---|---|
| 1 | Video discovery, probe, proxy, audio and hash-validated cache | Implemented and exercised |
| 2 | Shot detection, ASR, OCR and hybrid segmentation | Implemented and exercised |
| 3 | Keyframes, frame captions, segment records and embeddings | Implemented; run on cached benchmark data |
| 4 | Per-segment evidence-trigger cues and optional LLM judgment | Implemented; 18 videos run, not accuracy-evaluated |
| 5 | Atomic verifiable claim generation | Planned |
| 6 | Text and visual retrieval | Planned |
| 7 | Support/refute/irrelevant evidence classification | Planned |
| 8 | Provenance-aware adjudication | Planned |
| 9 | Sufficiency and conflict assessment | Planned |
| 10 | Calibration and abstention | Planned |
| 11 | Cited explanation generation | Planned |
| 12 | End-to-end judgment integration | Planned |
| 13–16 | Baselines, metrics, ablations and error analysis | Planned |

## Pipeline

```mermaid
flowchart LR
    A[Video file] --> B[Probe + proxy + WAV]
    B --> C[Shots + ASR]
    B --> D[OCR on original]
    C --> E[Hybrid segments]
    D --> E
    E --> F[Keyframes]
    F --> G[Observation captions]
    G --> H[Per-segment records]
    H --> I[Text + image embeddings]
    I --> J[Evidence trigger]
    J --> K[Planned: claims and retrieval]
    K --> L[Planned: evidence classification]
    L --> M[Planned: adjudication and abstention]
```

### Implemented stages

- **probe:** FFprobe metadata, display dimensions, codecs, audio presence and SHA-256.
- **media:** H.264 proxy and 16 kHz mono WAV, with a configurable proxy height.
- **shots:** PySceneDetect content or adaptive shot boundaries.
- **asr:** faster-whisper with word timestamps, VAD, no-speech/low-confidence flags and automatic
  CPU fallback for GPU failures.
- **ocr:** RapidOCR at 1 fps on the original video, track merging and heuristic tags for subtitles,
  overlays and watermark candidates.
- **segments:** shot cuts and speech pauses merged into contiguous 3–15 second segments by default.
- **keyframes:** representative, visually diverse frames selected per segment.
- **captions:** optional Ollama VLM observations in a Pydantic-compatible structured form.
- **records:** ASR, OCR, captions and keyframes assembled into one typed record per segment.
- **embeddings:** bge-m3 text vectors and CLIP image vectors.
- **trigger:** cheap claim/on-screen/structural cues plus an optional Ollama text judgment. Results
  are ranked and capped without issuing a video-level verdict.

### Cache and scheduling

Stages run one at a time over all videos. Results are stored as JSON envelopes in
`data/cache/<video_id>/`; binary artifacts are stored beside them. Every record includes a SHA-1
parameter/upstream hash. Changing configuration invalidates that stage and its downstream stages.

An interrupted run resumes from missing or stale records. One bad video is logged in
`data/cache/_errors.jsonl` and does not stop the batch; three identical consecutive failures abort
the current stage.

## Requirements

- Python 3.10–3.12
- FFmpeg and FFprobe on `PATH`
- Optional NVIDIA GPU for Whisper and embeddings
- Ollama for the implemented caption and trigger stages

## Install

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[dev]"
python -m pip install rapidocr onnxruntime
python -m pip install -U av faster-whisper
```

On Ubuntu, activate with `source .venv/bin/activate` and install FFmpeg with `apt install ffmpeg`.
The package's optional `embeddings` extra adds the embedding dependencies:

```bash
python -m pip install -e ".[dev,embeddings]"
ollama pull qwen3.5:4b
ollama pull qwen3-vl:4b-instruct-q4_K_M
```

## Quick start

Place videos in `data/raw/videos/`, then run:

```bash
vidauth run --stages probe media shots asr ocr segments --limit 3
vidauth status
vidauth report
```

Run all implemented stages for all videos:

```bash
vidauth run
vidauth triggers --id video_001 --top 15
python scripts/trigger_summary.py
```

| Command | Purpose |
|---|---|
| `vidauth run --stages ... [--limit N] [--ids a b] [--force]` | Run selected stages |
| `vidauth status` | Table of stage state and unresolved errors |
| `vidauth report` | Modality coverage summary |
| `vidauth check-model` | Test the configured Ollama model's JSON behavior |
| `vidauth triggers --id <video_id> --top N` | Inspect the highest-ranked trigger segments |

## Configuration

`configs/default.yaml` contains the project defaults. Important groups are:

| Section | Purpose |
|---|---|
| `media` | Proxy resolution/codec/fps and extracted audio sample rate |
| `shots` | Shot detector and thresholds |
| `asr` | Whisper model, device, compute type, VAD and confidence flags |
| `ocr` | Sampling rate, resolution, deduplication and track merging |
| `segmentation` | Minimum/maximum segment length and boundary snapping/splitting |
| `keyframes` | Candidate fps, diversity threshold and frames per segment |
| `captions` | Ollama VLM, context, retries and timeout |
| `embeddings` | Text/image model IDs and batch size |
| `trigger` | LLM mode, cue weights, threshold, caps and provenance reserve |
| `runtime` | Ollama URL and model unloading behavior |

## Outputs

| File | Content |
|---|---|
| `probe.json` | Duration, display dimensions, codecs, audio and SHA-256 |
| `media.json`, `proxy.mp4`, `audio.wav` | Proxy video and 16 kHz mono audio |
| `shots.json` | Shot intervals and cut times |
| `asr.json` | Language, timestamped words/segments and quality flags |
| `ocr.json` | OCR tracks with text, time range, box, persistence and tag |
| `segments.json` | Contiguous temporal segments and boundary types |
| `keyframes.json` | Selected frame times and paths |
| `captions.json` | Observation-only frame descriptions and frame-level errors |
| `records.json` | Typed per-segment multimodal records |
| `embeddings.json`, `embeddings.npz` | Segment text vectors and keyframe image vectors |
| `trigger.json` | Per-segment cues, rank, optional LLM judgment and trigger decision |

## Review scripts

- `scripts/segmentation_sweep.py` compares segmentation grids using cached probe, shot and ASR data.
- `scripts/make_review_sheet.py` creates a blinded trigger-labeling sheet.
- `scripts/eval_review_sheet.py` summarizes labels and reports indicative trigger precision/recall.
- `scripts/trigger_summary.py` summarizes cue activity, trigger counts and LLM failures.

## Repository state

The cache currently contains 18 benchmark videos. All 18 have probe, media, shots, ASR, OCR,
segments, keyframes, captions, records, embeddings and trigger records. The cache summary reports
1,222 segments, 3,477 caption items and 56 caption failures. ASR covers 18/18 videos, OCR 18/18,
with 3 no-speech flags and 1 low-confidence flag.

These numbers describe current data coverage and execution behavior, not detection accuracy.

## Testing

Install the development extra and run:

```bash
python -m pip install -e ".[dev]"
$env:PYTHONPATH="src"
python -m pytest -q
```

Tests combine synthetic media with fake/stand-in models and include cache, ASR, OCR, segmentation,
records, embeddings and trigger checks. Real-model quality must be checked manually against the
cached benchmark results.

## Dataset and responsibility

The current benchmark is EVID-Bench (222 manipulated videos; 18 locally cached in this checkout).
Authentic negatives and segment/time-span labels are absent. The dataset and source videos have
separate licensing and redistribution considerations.

This is research code. A trigger score is not a verdict, and retrieved evidence may be wrong or
circular. Automated judgments must not be used for moderation or accusation without human review.

For architecture, implementation detail and scaling guidance, see [documents/DESIGN.md](documents/DESIGN.md),
[documents/PROGRESS_REPORT.md](documents/PROGRESS_REPORT.md) and [documents/SCALING.md](documents/SCALING.md).
