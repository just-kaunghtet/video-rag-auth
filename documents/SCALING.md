# Scaling guide

This document describes how to scale the project beyond its 6 GB laptop baseline and the work that
must be completed before more hardware is useful.

## 1. Current scale

| Resource | Current configuration |
|---|---|
| GPU | RTX 4050 Laptop, 6 GB VRAM |
| RAM | 16 GB |
| ASR | faster-whisper, default `small` |
| OCR | CPU RapidOCR |
| Captions | qwen3-vl via Ollama |
| Trigger | qwen3.5:4b via Ollama |
| Relation classifier | optional qwen3.5:4b via Ollama, disabled by default |
| Text retrieval | local SQLite FTS5 over `data/evidence/documents.jsonl` |
| Embeddings | bge-m3 text and CLIP image models |
| Execution | one process, stage-major across videos |
| Storage | JSON plus binary artifacts in `data/cache` |

Current cache state: 18 videos, 132.6 minutes, 1,372 shots and 1,222 segments.

## 2. Cheapest optimizations

Apply these before purchasing hardware:

1. **Tune segmentation.** Use `scripts/segmentation_sweep.py` to reduce 3–15 second units into a
   coarser grid for long videos.
2. **Pre-trigger before captions.** Captions are unnecessary for segments that contain no useful
   visual or textual change.
3. **Limit keyframes.** Keep one frame for static segments and two or three only for visibly changing
   segments.
4. **Use a model cascade.** Use a 2B model for the cheap gate and a 4B model only for the candidates.
5. **Keep the cache warm.** Parameter hashes make upstream recomputation unnecessary.
6. **Cap trigger LLM calls.** The existing `llm_max_per_video` and candidate threshold are important
   controls.
7. **Keep retrieval local and auditable.** The current stage hashes its JSONL corpus and caches
   result metadata. Add only permitted documents and curator-assigned source groups.

## 3. Hardware tiers

Model memory numbers are rules of thumb. 4-bit weights commonly require roughly 0.5–0.6 GB per billion
parameters, plus context and vision encoder memory.

| Tier | Example hardware | Practical changes |
|---|---|---|
| Baseline | 6 GB GPU, 16 GB RAM | 2–4B models, one model at a time |
| 12–16 GB | 12–16 GB GPU | 8–9B models, larger Whisper, longer context |
| 24 GB | 24 GB GPU/workstation | 30B 4-bit or strong local alternatives, more frames |
| 48–80 GB | Workstation/cloud A100/H100 | 70B models, batched inference, vLLM/SGLang |
| Multi-GPU | GPU node | Fine-tuning, parallel batches and benchmark sweeps |

More RAM and SSD capacity are also needed for proxies, keyframes and embedding caches.

### What larger hardware enables

- Larger and higher-quality reasoning/caption models.
- Longer context for segment histories and retrieved documents.
- More image frames per model call.
- Parallel inference or a persistent local model server.
- Training trigger, relation or sufficiency classifiers.

Hardware does not create authentic negatives, time-span labels or a source-video index.

## 4. Software model backends

Future stages should use a backend interface such as:

```python
class LLMBackend(Protocol):
    def complete_json(
        self,
        prompt: str,
        images: list[bytes],
        schema: dict,
        **options,
    ) -> dict: ...
```

Possible implementations are Ollama, vLLM/SGLang OpenAI-compatible servers and hosted providers.
Configuration—not stage code—should select the backend.

Keep local-only and hosted/hybrid results in separate result tables.

## 5. Hosted models

Hosted APIs are most useful for:

- adjudication and final explanation;
- cross-source visual comparison;
- hard claims with few calls;
- development-set labeling for distillation;
- evaluation judging.

Keep high-volume stages local: FFprobe/FFmpeg, shot detection, ASR, OCR, keyframes and embeddings.

Controls:

- send only triggered segments;
- cache raw prompts, inputs and responses;
- start with cheap escalation and use a stronger model only on low confidence;
- log provider, exact model ID, date, tokens and cost;
- set temperature to zero for repeatable experiments;
- store raw output before post-processing;
- check dataset/provider terms before uploading media or frames;
- preserve per-stage cost and latency metrics.

Hosted model IDs and weights can change, so exact reproduction is not guaranteed.

## 6. Retrieval scaling

The current local retrieval baseline:

- uses one SQLite FTS5 lexical index;
- retains source URL, title, publisher, publication/collection date and license note;
- groups exact normalized-content duplicates and supports curator-provided source groups;
- caches results against the corpus content hash;
- treats retrieved passages as candidates, never as truth.

Visual/source-video retrieval and external fetches are not implemented. Postgres plus object storage
may be useful for a distributed corpus, but only after the local baseline has measured recall and
the corpus rights are established.

## 7. Data scaling

Needed additions are independent of model capacity:

- reviewed authentic source and non-manipulated negatives;
- adjudicated segment/time-span annotations;
- source-video index and retrieval ground truth;
- segment-level trigger labels;
- human-validated support/refute/irrelevant evidence labels;
- multilingual ASR/OCR test sets;
- additional manipulation types and platforms.

Active learning should prioritize uncertain trigger segments and high-value source comparisons.

## 8. Infrastructure scaling

| Current | Larger scale |
|---|---|
| JSON cache | Postgres metadata plus object storage |
| One process | Job queue and GPU workers |
| Local paths | Configured storage roots and containers |
| Manual runs | Experiment tracking and pinned environments |
| Ollama | Optional vLLM/SGLang behind the backend interface |
| GitHub Actions CI | Unit tests plus pipeline smoke tests |

Use resumable jobs: one video or stage can fail without discarding the batch.

## 9. Capacity planning

```python
def estimate(videos, minutes_per_video, segment_len_s,
             keyframes_per_segment, seconds_per_caption,
             triggered_fraction=1.0):
    segments = videos * minutes_per_video * 60 / segment_len_s
    captions = segments * keyframes_per_segment * triggered_fraction
    return {
        "segments": round(segments),
        "captions": round(captions),
        "caption_hours": round(captions * seconds_per_caption / 3600, 1),
    }
```

Example for the cached benchmark scale:

- 222 videos;
- 7.4 minutes per video;
- 6.5 second segments;
- 2.9 keyframes/caption-equivalent items;
- replace the caption seconds with a measured value.

The full-benchmark extrapolation assumes the remaining 204 videos resemble the 18 cached videos,
which is not yet proven.

## 10. What scaling does not fix

- Missing negatives and annotated spans.
- Sparse trigger labels.
- A source that cannot be found or is not archived.
- Weak 4B models on cross-modal and multi-step reasoning.
- Duplicate/circular sources.
- LLM judge bias.
- AI-generated manipulations that frontier systems also find difficult.
- Reliable video authentication without a permitted evidence corpus and reviewed labels.

Scaling should follow measurements: stage time, memory, calls per video, trigger review quality,
retrieval recall and final selective accuracy.

## 11. Suggested roadmap

1. **Phase A:** annotate the existing grouped manifest and obtain approved authentic negatives.
2. **Phase B:** populate a permitted local corpus and measure lexical retrieval recall.
3. **Phase C:** validate claim extraction and evidence relations with blinded human labels.
4. **Phase D:** add visual/source retrieval and a cited human-review interface.
5. **Phase E:** fit calibration and select thresholds on disjoint adjudicated development groups,
   then evaluate once on test.
6. **Phase F:** compare larger models and distributed storage only after quality and cost baselines.
