# vidauth: how it works, how the code works, and why it is built this way

This document explains the project for someone who has read the README and wants to understand,
modify or extend the code. It covers (1) how data flows through the system, (2) how each module
works, and (3) the design choices and the reasons behind them.

**Status note.** Steps 1 and 2 (video I/O, shots, ASR, OCR, segmentation) are complete and
validated. Steps 3 and 4 (keyframes, captions, records, embeddings, trigger) exist as draft code that has
only been exercised with stand-in models. Steps 5 onward are planned, so they are described as design
intent only. Sections are labelled **[done]**, **[draft]** or **[planned]**.

---

## 1. The problem and the constraints

The project authenticates claims in short videos with retrieval-augmented reasoning: split a video
into segments, decide which segments need outside evidence, retrieve and classify evidence,
adjudicate, and either give a calibrated judgment or **abstain**.

Three constraints shape almost every decision:

1. **Local only, 6 GB VRAM.** The target machine is a laptop with an RTX 4050 (6 GB) and 16 GB RAM.
   Models run through Ollama or local Python libraries. No cloud APIs.
2. **Evidence-dependent misinformation.** The benchmark (EVID-Bench) contains forgeries that cannot be
   detected from the video alone: omissions, reordered clips, spliced sources, identity and object
   edits. So the system must be built around *retrieving outside evidence*, not just inspecting pixels.
3. **Research reproducibility.** Results must be repeatable and auditable, so every intermediate result
   is cached, versioned by its parameters, and kept available for human inspection.

---

## 2. Data flow

```
 video file
    │
    ▼
 probe ──► media (proxy.mp4 + audio.wav) ──► shots (PySceneDetect on proxy)
    │                      │
    │                      └──► asr (faster-whisper on audio.wav)
    └──► ocr (RapidOCR on frames from the ORIGINAL video)
                    │
                    ▼
 segments  = shots (cuts) + asr (speech boundaries)          ← end of Step 2
                    │
                    ▼  [draft: Step 3]
 keyframes ──► captions (Qwen3.5 via Ollama) ──► records ──► embeddings
                                                    │
                                                    ▼  [draft: Step 4]
                                                 trigger  ──► (planned: claims → retrieval → evidence
                                                              classification → adjudication →
                                                              sufficiency → calibration/abstention →
                                                              explanation)
```

Everything is addressed by **video id** (the file name without extension) and **timestamps in seconds
on the original video's timeline**. The proxy video and the extracted audio share that timeline, so a
time in any record means the same moment in every other record.

### Stage dependency table

| Stage | Depends on | Heavy resource | Status |
|---|---|---|---|
| `probe` | none | CPU | done |
| `media` | probe | CPU (ffmpeg) | done |
| `shots` | probe, media | CPU | done |
| `asr` | probe, media | GPU (Whisper) | done |
| `ocr` | probe | CPU (ONNX) | done |
| `segments` | probe, shots, asr | CPU | done |
| `keyframes` | media, segments | CPU | draft |
| `captions` | keyframes | GPU via Ollama | draft |
| `records` | probe, segments, asr, ocr, keyframes, captions | CPU | draft |
| `embeddings` | records | GPU or CPU | draft |
| `trigger` | records, embeddings | Ollama (optional) | draft |

---

## 3. Core machinery (how the framework works) [done]

### 3.1 Stages
A stage is a small class (`stages.py`) with:
- `name` and `deps` (names of upstream stages),
- `own_params(cfg)`: the configuration values that affect its output,
- `setup(cfg)` / `teardown(ctx)`: load and release a heavy model **once per stage**, not per video,
- `run(ctx, video_id, path, cache, cfg)`: compute one video's result, returned as a Pydantic record.

Stages read upstream results from the cache with `cache.require(video_id, "stage", Model)`, which raises
a clear error if the upstream stage has not run.

### 3.2 The cache
Each result is a JSON file `data/cache/<video_id>/<stage>.json` wrapped in an envelope:

```json
{"stage": "shots", "params_hash": "a1b2c3d4e5f6", "created_at": "...", "data": { ... }}
```

- **Parameter hashes include upstream stages.** `stage_hash(name)` hashes the stage's own parameters
  *and* the hashes of its dependencies. Changing `media.proxy_height` therefore invalidates `shots`,
  `segments`, and everything after them, but not `asr` ... unless a dependency changed. This gives exact,
  automatic invalidation without a manual "clear cache" step.
- **Atomic writes.** Records are written to a temporary file and moved into place with `os.replace`,
  so an interrupted run never leaves a half-written record. A corrupt or truncated JSON file is treated
  as missing.
- **Binary artifacts** (proxy video, audio, keyframes, embeddings) live next to the JSON records, and
  records store their paths.

### 3.3 The scheduler
`scheduler.run_pipeline` runs **stage by stage across all videos**, not video by video:

```
for stage in ordered stages:
    todo = videos whose cached record is missing or stale (or all, with --force)
    if the stage uses the GPU: ask Ollama to unload its models
    ctx = stage.setup()           # load the model once
    for video in todo:
        try: result = stage.run(...); cache.put(...)
        except: log to _errors.jsonl and continue
        stop the stage after 3 identical consecutive failures
    stage.teardown(); free GPU memory
```

Why stage-major: only one heavy model is resident at a time, models load once per stage instead of once
per video, and a run can be interrupted and resumed at any point.

Error handling: one bad video never stops a batch, but three identical failures in a row abort the stage,
because that pattern means a systematic problem (a library mismatch, a missing model) rather than a bad
file. The message is also written to `data/cache/_errors.jsonl`.

### 3.4 Configuration
`config.py` defines typed Pydantic sections (`media`, `shots`, `asr`, `ocr`, `segmentation`, ...) loaded
from `configs/default.yaml`. Missing keys fall back to code defaults. Each stage hashes its own section.

### 3.5 CLI and inspection
`vidauth run` executes stages, `vidauth status` prints a per-video table (stage done/stale/missing, duration,
shots, segments, captions) plus the latest errors, and `vidauth report` summarises modality coverage.
`status` exists because a coverage summary cannot tell you *which* videos are missing a stage.

---

## 4. Module-by-module walkthrough

### 4.1 Video I/O (`io/`) [done]
- **`probe.py`**: calls `ffprobe`, returns `VideoMeta` (duration, fps, width/height, codecs, audio
  presence, size, SHA-256). Width and height are reported in *display orientation*: phone videos store
  landscape pixels plus rotation metadata, and the code swaps dimensions for 90°/270° rotation. The hash
  identifies the exact file used in an experiment.
- **`normalize.py`**: `make_proxy` re-encodes to a small, audio-free H.264 video (default 360p, never
  upscales). `extract_audio` writes 16 kHz mono PCM, the format Whisper expects.
- **`frames.py`**: extracts frames with ffmpeg's `fps` filter (frame *k* is at `t = k / fps`) and reads
  images through `np.fromfile` + `cv2.imdecode`, because `cv2.imread` fails on non-ASCII paths on Windows.

### 4.2 Shot detection (`shots/detect.py`) [done]
PySceneDetect (`ContentDetector`, or `AdaptiveDetector` for fast motion) runs on the proxy.
`_to_shots` makes the result **contiguous and clamped** to the video duration, so the shot list always
tiles `[0, duration]` and a video with no detected cut yields a single shot. `ShotResult.cuts` is the
list of cut times used by the segmenter.

### 4.3 ASR (`asr/transcribe.py`) [done]
- `WhisperASR` wraps faster-whisper with word timestamps and VAD, loaded lazily and closed after the stage.
- The WAV is read into a float32 array and **passed to the model directly**, bypassing faster-whisper's
  PyAV decoder. That decoder broke on some PyAV/faster-whisper version combinations, and the audio is
  already in the exact format needed.
- `build_result` is a **pure function** that drops hallucinated segments (high `no_speech_prob` *and* low
  `avg_logprob`), computes speech duration and mean word confidence, and sets flags:
  `no_audio`, `no_speech`, `low_conf`.
- CPU fallback happens **only for GPU-type errors** (CUDA, cuBLAS, out of memory, ...). Other errors would
  fail identically on CPU, so they surface immediately.
- `speech_boundaries` returns candidate cut points for the segmenter: segment ends plus the midpoint of
  every pause of at least 0.5 s between words.

### 4.4 OCR (`ocr/`) [done]
- **`engine.py`**: adapter around RapidOCR (supports both the `rapidocr` and the legacy
  `rapidocr_onnxruntime` packages; `backend: auto` tries the current one first). It returns boxes with
  normalised coordinates and a clear install message if neither package imports.
- **`extract.py`**: extracts frames at 1 fps from the **original** video at up to 720p (subtitles need
  resolution), computes a tiny grayscale signature per frame, and **reuses the previous OCR result** when
  a frame barely changed, which skips most work on static scenes.
- **`tracks.py`**: merges per-frame detections into **tracks** ("one subtitle = one track"). A detection
  joins an open track if its text is similar (`SequenceMatcher` ratio ≥ 0.85 on normalised text) and its
  position is close; a track survives up to 2 s without being seen. Each track gets a tag:
  - `watermark_candidate`: visible for at least 80% of the video and hugging an edge,
  - `subtitle`: in the lower third and short-lived,
  - `overlay`: everything else (titles, scoreboards, labels).
  These tags are heuristics and should be checked on real data.

### 4.5 Segmentation (`segmentation/segmenter.py`) [done]
`build_segments` combines shot cuts and speech boundaries into contiguous segments:

1. **Combine.** Speech boundaries within 0.4 s of a cut snap onto the cut (labelled `cut+speech`);
   others stay as `speech`.
2. **Merge short segments** (< 3 s). The weaker boundary is removed: a speech-only boundary is weaker than
   a shot cut. Ties remove the boundary that gives the smaller merged segment.
3. **Split long segments** (> 15 s). Snap to speech pauses if every piece stays within the length limits;
   otherwise cut into equal windows (`split-fixed`).

Guarantees (checked by randomised tests): segments are contiguous, cover the whole video, are never
longer than the maximum, and are never shorter than the minimum (for videos longer than the minimum).
Segment ids are `{video_id}_s{idx:03d}`. `segmentation/eval.py` provides `boundary_f1` and
`span_containment` for evaluating against annotated spans.

### 4.6 Keyframes (`keyframes/select.py`) [draft]
Candidate frames are sampled at 2 fps from the proxy. Per segment, **farthest-point selection** starts from
the first candidate and repeatedly adds the frame most different from those already chosen (mean absolute
difference of 32×18 grayscale signatures). It stops at 3 frames or when nothing is at least
`dup_threshold` different. A static talking-head segment therefore yields one keyframe; a segment with real
visual change yields up to three. This keeps the number of vision-model calls, the dominant cost, low.

### 4.7 Captions (`captions/`) [draft]
- **`ollama_client.py`**: a stdlib-only client (no extra dependency). `complete_json` sends one structured
  request to `/api/generate` (default) or `/api/chat`, with an optional `think` flag that is dropped
  automatically if the server rejects it. `extract_json` parses leniently (plain JSON, fenced blocks, or
  the outermost braces) and reports whether the raw reply was *strict* JSON.
- **`caption.py`**: **one image per call** with an observation-only prompt: describe only what is visible,
  do not name people, do not name places unless text says so, do not judge authenticity, copy visible text
  exactly, put uncertainty in an `uncertain` field. The output schema is `FrameCaption`, and a validator
  fixes common small-model slips (a list where a string belongs, `null` fields). A failed frame is
  **recorded with its error**, not fatal; an unreachable server aborts that video immediately.
- **`check.py`** (`vidauth check-model`): tests the configured model on a synthetic image against both
  endpoints and reports whether the schema was enforced, whether text was read, and the latency.

### 4.8 Records (`records/assemble.py`) [draft]
Pure Python that builds one `SegmentRecord` per segment: ASR text and mean word confidence for the words
inside the segment, OCR tracks overlapping it (watermarks kept separately), keyframes with captions,
quality **flags** (`no_audio`, `no_speech`, `low_asr_conf`, `no_ocr`, `no_captions`), and
`text_for_retrieval`:

```
Speech: ...
On-screen text: ... | ...
Visual: ...
```

Missing modalities are flagged explicitly so later stages can tell "nothing there" from "extraction failed".

### 4.9 Embeddings (`embeddings/`) [draft]
bge-m3 embeds each segment's `text_for_retrieval`; a CLIP model embeds each keyframe. Vectors are
L2-normalised, stored as float16 in `embeddings.npz` with a mask for empty text and the segment index of
every keyframe. The backends sit behind small interfaces so tests can substitute stand-ins.

### 4.10 Trigger (`trigger/`) [draft]
Decides which segments need external evidence and of what kind.
- **`cues.py`**: model-free scores in [0, 1]: claim density (numbers, years, money, proper nouns, event
  words), informative on-screen text, **visual discontinuity** and **topic shift** between neighbouring
  segments (cosine distance, normalised with a median/MAD z-score within the video), and watermark changes.
- **`llm.py`**: a text-only model judgment over the segment plus its neighbours and the cue values, returning
  `needs_evidence`, check types, up to three checkable statements, confidence and a short rationale.
- **`decide.py`**: cues are combined with **noisy-OR** (`1 − ∏(1 − wᵢcᵢ)`), blended with the model's
  probability, ranked, thresholded and capped per video. A video may have zero triggered segments.
- **`eval.py`**: precision/recall/recall@k and threshold sweeps against annotated spans.

### 4.11 Planned stages [planned]
Claim generation, retrieval, evidence classification, adjudication, sufficiency and conflict assessment,
calibration and abstention, explanation, baselines and evaluation. See the README for the intended
behaviour; nothing here is implemented.

---

## 5. Design choices and reasons

### 5.1 Architecture
| Choice | Reason |
|---|---|
| **Stage-major execution** | One heavy model in VRAM at a time; models load once per stage; interrupt and resume anywhere. |
| **Hash-validated cache including upstream hashes** | Automatic, exact invalidation when a parameter changes; results stay auditable. |
| **Pydantic records as the interface between stages** | Typed, validated, self-documenting; downstream code never parses ad-hoc JSON. |
| **Pure functions for the logic** (`build_result`, `build_tracks`, `build_segments`, `assemble_video_record`, cues) | Testable without models; the heavy I/O wrappers stay thin. |
| **Injectable backends** (embedding models, a fake Ollama server in tests) | Tests check plumbing without downloading weights. |
| **Per-video error isolation + abort on repeated identical failures** | Keeps long batches alive without burning hours on a systematic error. |

### 5.2 Video processing
| Choice | Reason |
|---|---|
| **Low-res proxy for shots and keyframes** | Cut detection and keyframe diversity do not need full resolution; it is much faster. |
| **OCR on the original at 720p** | Subtitles are small; the proxy would hurt accuracy. |
| **ffmpeg for frame extraction** | Handles rotation and gives exact timestamps; OpenCV seeking is inaccurate. |
| **No native MP4 input to the vision model** | Ollama's chat interface takes images, so the pipeline extracts timestamped frames; this is stated honestly in results. |
| **RapidOCR on CPU** | Leaves the whole GPU free for Whisper and the language model; bundles Chinese + English models. |
| **Whisper receives an array, not a path** | Avoids a PyAV decoding incompatibility seen in practice. |
| **Watermarks are tagged, not discarded** | A *change* in watermark between segments is a useful source-switch signal. |

### 5.3 Segmentation
| Choice | Reason |
|---|---|
| **Hybrid: shot cuts + speech pauses** | Cuts mark visual source changes; speech pauses mark narrative units; neither is sufficient alone, especially for edited videos. |
| **Snap speech boundaries onto nearby cuts** | The two signals usually describe the same boundary; avoids sliver segments. |
| **Merge by removing the weaker boundary** | Preserves the strongest evidence of a source change. |
| **Hard minimum and maximum length** | Segments must be large enough to contain a claim and small enough to localise it and fit a model prompt. |
| **Defaults (3 s / 15 s) are a starting point** | Benchmark videos can be minutes long and produce many segments; these need tuning against annotated spans. |

### 5.4 Models and prompting (draft code)
| Choice | Reason |
|---|---|
| **One 4B-class model (Qwen3.5-4B) for captions and reasoning** | Fits 6 GB, avoids model swapping, and is reported to be stronger than the previous 4B vision model; it must still be validated on this task. |
| **`/api/generate` by default, lenient JSON parsing, `check-model`** | Qwen3.5 on Ollama has had a bug where JSON-schema output is ignored on the chat endpoint when thinking is off; these three measures make failures visible and survivable. |
| **Thinking off for captions** | Captioning does not need reasoning and thinking tokens cost time and memory. |
| **One image per call** | More reliable for a small model than multi-image prompts and keeps memory bounded. |
| **Observation-only captions** | Separates what is visible from interpretation, so the captioner cannot smuggle in unverified claims, identities or locations. |
| **Text-first cascade** | Convert the video to structured text once, then reason over text; comparing 64+64 frames per pair does not fit in 6 GB. |
| **Failures recorded, not hidden** | `captions_failed` and `llm_error` fields make quality problems measurable. |

### 5.5 The trigger
| Choice | Reason |
|---|---|
| **Not claim-only** | Many benchmark forgeries (omission, reordering, splicing, identity/object edits) contain no checkable statement; cues for discontinuity and source change catch what text cannot. |
| **Noisy-OR combination** | Transparent and monotone: any strong cue is enough, weak cues add up, and each weight is interpretable and tunable. |
| **Robust (median/MAD) z-scores per video** | "Unusual" is relative to the video's own style; normalisation avoids global thresholds. |
| **Model judgment only on promising segments** | Bounds the number of model calls on long videos. |
| **Zero triggered segments is allowed** | Needed later so the system can abstain or declare nothing suspicious. |

### 5.6 Research integrity
- **Retrieval rank, view counts and source popularity are never treated as evidence of truth.**
- **No verdict from sampled frames.** Per-segment analyses are preliminary; a video-level judgment comes only
  after retrieval, adjudication and calibration.
- **Abstention is a first-class outcome**, with calibration tuned on a development split only.
- **The held-out test split is frozen** and never used to tune prompts or thresholds.
- Results from a 4B local backbone are **not comparable** to published frontier-model numbers and must
  be reported as such.

---

## 6. Alternatives considered

| Alternative | Why it was not chosen |
|---|---|
| Qwen3-VL-4B | Superseded: Qwen3.5-4B is reported stronger and fits the same budget. Switching required the structured-output precautions above. |
| 8B vision models | The 4-bit weights alone are about the size of the whole 6 GB card. |
| Feeding 64 frames per video to the model | Tens of thousands of image tokens; does not fit in memory. |
| PaddleOCR | Heavier to install and uses the GPU; RapidOCR runs on CPU with bundled models. |
| A database (SQLite/Postgres) for the cache | JSON files are inspectable, diffable and need no server; fine for hundreds of videos. |
| Frame-by-frame video-model inference | Too slow and memory-hungry; segment-level keyframes keep calls bounded. |
| Concurrency (parallel videos or model calls) | A single 6 GB GPU gains little from it; sequential stages are simpler and safer. |

---

## 7. How to extend the project

**Add a stage**
1. Define a Pydantic result record in `schemas.py`.
2. Write the logic as a **pure function** where possible, plus a thin model/IO wrapper.
3. Subclass `Stage` in `stages.py`: set `name`, `deps`, `own_params`, and implement `run` (and
   `setup`/`teardown` if it loads a model).
4. Register it in `STAGES` and insert it in `STAGE_ORDER` after its dependencies.
5. Add unit tests for the pure function and an end-to-end test using stand-in models.

**Swap a model:** change the config value (for example `captions.model`). The stage hash changes, so the
stage and its dependents recompute automatically. Record the model tag with every experiment.

**Add a language:** check Whisper's language handling, the OCR models, and the cue lexicons in
`trigger/cues.py` (currently English-leaning with a few Chinese terms).

**Tune segmentation:** adjust `segmentation.*` and evaluate with `boundary_f1` and `span_containment` on
the annotated development subset. Changing these invalidates everything after `segments`, so tune before
running the expensive stages on all videos.

---

## 8. Testing strategy

- **Pure-function unit tests** for ASR filtering, OCR track merging, segmentation (including randomised
  property tests), cache behaviour, keyframe selection, record assembly, trigger cues and fusion.
- **End-to-end tests on a synthetic video** (three solid-colour scenes with burned-in captions) for
  probe, media, shots, OCR and the downstream stages.
- **Stand-ins for heavy dependencies:** a fake Ollama HTTP server (including simulated bugs such as a
  rejected `think` flag or an ignored schema), a fake Whisper model, fake embedding backends.
- **What tests cannot show:** quality of real Whisper, OCR and language-model output. That is validated by
  running on real videos, reading `vidauth status`, and hand-checking samples (for example 20 captions for
  invented text or identities).

---

## 9. Known limitations and open questions

- **Segment granularity.** Long videos produce many 3-15 s segments; later stages may need coarser units or
  an early trigger to cut cost. The right default depends on the real duration distribution.
- **Heuristic thresholds** (OCR tags, trigger cue weights, visual and topic distances) are untuned guesses.
- **Language coverage** of cue lexicons and prompts is limited.
- **Audio can be missing or unreliable** in edited videos, so ASR is not always usable.
- **Dataset gaps:** no authentic negatives, no time-span annotations, no segment-level labels, and a small
  sample (about 4 videos per type-topic cell).
- **Model reliability on Ollama** can change between versions; `vidauth check-model` exists for that reason.
- **Draft code (Steps 3 and 4) is unvalidated** on real data.

---

## 10. Glossary

- **Stage:** one unit of the pipeline (for example `shots`) with its own cached result per video.
- **Stage-major:** running one stage over all videos before the next stage.
- **Proxy:** a low-resolution, audio-free copy of the video used for cheap visual processing.
- **Segment:** a contiguous time range of a video; the unit for evidence decisions.
- **Boundary kind:** why a segment edge exists (`cut`, `speech`, `cut+speech`, `split-speech`,
  `split-fixed`, `start`, `end`).
- **Track (OCR):** one piece of on-screen text merged across consecutive sampled frames.
- **Keyframe:** a representative frame chosen to describe a segment.
- **Trigger:** the decision that a segment needs outside evidence.
- **Abstain:** declining to give a judgment because the evidence is insufficient.