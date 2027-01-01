# vidauth

Local, low-VRAM research code for authenticating claims in short-form videos with
retrieval-augmented reasoning. The implemented pipeline extracts a probe, proxy, shots, speech,
on-screen text, temporal segments, keyframes, frame observations, multimodal segment records,
embeddings and evidence-trigger scores. The downstream claim, local retrieval, relation and
claim-level adjudication stages are implemented as research baselines. Calibrated final decisions
remain unavailable until reviewed development labels and licensed evidence are supplied.

The project targets a single laptop GPU such as an RTX 4050 (6 GB VRAM) with 16 GB RAM. It uses
FFmpeg, faster-whisper, PySceneDetect and RapidOCR locally, and Ollama for optional caption and
trigger language-model calls.

![System Architecture](Picture1.png)

## Current status

| Step | Component | Status |
|---|---|---|
| 1 | Video discovery, probe, proxy, audio and hash-validated cache | Implemented and exercised |
| 2 | Shot detection, ASR, OCR and hybrid segmentation | Implemented and exercised |
| 3 | Keyframes, frame captions, segment records and embeddings | Implemented; run on cached benchmark data |
| 4 | Per-segment evidence-trigger cues and optional LLM judgment | Implemented; 18 videos run, not accuracy-evaluated |
| 5 | Source-grounded claim candidates | Implemented heuristic; atomicity requires review |
| 6 | Local text evidence retrieval | Implemented SQLite FTS5 baseline; corpus is empty by default |
| 7 | Support/refute/irrelevant classification | Implemented optional Ollama stage; disabled by default |
| 8 | Provenance-aware claim adjudication | Implemented conservative claim-level aggregation |
| 9 | Sufficiency and conflict assessment | Implemented as supported/refuted/conflicted/insufficient states |
| 10 | Calibration and abstention | Implemented with disjoint dev groups; no fitted artifact without labels |
| 11 | Cited explanation generation | Source and decision inspection commands available; narrative generation planned |
| 12 | Cached stage integration | Implemented through claim adjudication |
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
    J --> K[Claim candidates]
    K --> L[Local text retrieval]
    L --> M[Evidence relations]
    M --> N[Claim adjudication and conflict]
    N --> O[Dev-only calibration and abstention]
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
- **claims:** separate speech and OCR candidates with modality and time provenance. Candidate
  atomicity and self-containment remain unverified and carry review flags.
- **retrieval:** SQLite FTS5 search over a curator-provided JSONL evidence corpus. Search rank is
  lexical relevance, not truth or support.
- **relations:** optional local Ollama classification into support, refute, irrelevant or unknown.
- **adjudication:** aggregates only high-confidence relations from curator-grouped independent
  sources and preserves conflicts. It does not authenticate the whole video.
- **evaluation:** group-level train/dev/test manifest, reviewed annotation schema, Platt calibration
  and risk-limited selective decisions. No calibration artifact is fitted from the unreviewed cache.

### Cache and scheduling

Stages run one at a time over all videos. Results are stored as JSON envelopes in
`data/cache/<video_id>/`; binary artifacts are stored beside them. Every record includes a SHA-1
parameter/upstream hash. Stage hashes include each source video's SHA-256. Retrieval hashes also
include the local corpus SHA-256. Changing inputs or configuration invalidates dependent stages.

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
| `vidauth evidence --id <video_id> --top N` | Inspect local retrieved documents and provenance |
| `vidauth relations --id <video_id>` | Inspect evidence relation labels and duplicate groups |
| `vidauth adjudication --id <video_id>` | Inspect claim-level sufficiency and conflict states |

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
| `claims` | Minimum candidate text lengths |
| `retrieval` | Local JSONL corpus, top-k and query length limit |
| `relation` | Disabled or Ollama model, generation limits and per-video budget |
| `adjudication` | Relation confidence and independent-source sufficiency thresholds |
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
| `claims.json` | Claim candidates with speech/OCR source and time provenance |
| `retrieval.json` | Local evidence matches with corpus hash and source metadata |
| `relations.json` | Support/refute/irrelevant/unknown labels and source grouping |
| `adjudication.json` | Claim-level support, refutation, conflict or insufficiency |

## Review scripts

- `scripts/segmentation_sweep.py` compares segmentation grids using cached probe, shot and ASR data.
- `scripts/make_review_sheet.py` creates a blinded trigger-labeling sheet.
- `scripts/eval_review_sheet.py` summarizes labels and reports indicative trigger precision/recall.
- `scripts/trigger_summary.py` summarizes cue activity, trigger counts and LLM failures.
- `scripts/prepare_evaluation_manifest.py` records video hashes and creates grouped train/dev/test splits.
- `scripts/calibrate_selective.py` fits a dev-only calibrator from disjoint, adjudicated group sets.

## Repository state

The existing cache contains 18 benchmark videos with probe, media, shots, ASR, OCR, segments,
keyframes, captions, records, embeddings and trigger records. The cache summary reports
1,222 segments, 3,477 caption items and 56 caption failures. ASR covers 18/18 videos, OCR 18/18,
with 3 no-speech flags and 1 low-confidence flag.

These numbers describe current data coverage and execution behavior, not detection accuracy.
The cache records predate source-aware hashes and are treated as stale until recomputed.

`data/evaluation/manifest.jsonl` records the local video hashes and deterministic grouped splits.
The current split is 11 train, 4 dev and 3 test. All 18 entries are unreviewed. There are no
authentic-negative labels or manipulated-span annotations. Calibration requires at least 10
independent groups in each of its disjoint development subsets, so the current dev split is too small.
`data/evidence/documents.jsonl` is not populated, so local retrieval currently returns no evidence.

## Testing

Install the development extra and run:

```bash
python -m pip install -e ".[dev]"
$env:PYTHONPATH="src"
python -m pytest -q
```

Tests combine synthetic media with fake/stand-in models and cover cache invalidation, dependency
checks, ASR, OCR, segmentation, records, embeddings, trigger cues, claims, retrieval, relation
classification, source grouping, adjudication, calibration and abstention. Run with
`python -m pytest -p no:cacheprovider -q`. Real-model quality and dataset accuracy remain unmeasured.

## Dataset and responsibility

The current benchmark is EVID-Bench (222 manipulated videos; 18 locally cached in this checkout).
Authentic negatives and segment/time-span labels are absent. The dataset and source videos have
separate licensing and redistribution considerations.

This is research code. Trigger scores and claim-level relation decisions are not video-level
authentication. Retrieval can be incomplete, circular or wrong. The local relation classifier is
disabled by default, and calibration requires adjudicated development observations. Automated
judgments must not be used for moderation or accusation without human review.

For architecture, implementation detail and scaling guidance, see [documents/DESIGN.md](documents/DESIGN.md),
[documents/PROGRESS_REPORT.md](documents/PROGRESS_REPORT.md) and [documents/SCALING.md](documents/SCALING.md).
