# Scaling the project: hardware, models, APIs and infrastructure

This document explains how to scale `vidauth` beyond its current setup (a laptop with an RTX 4050,
6 GB VRAM and 16 GB RAM), what each upgrade makes possible, and what scaling will **not** fix.
Numbers for hardware and model sizes are rules of thumb; verify them before buying or committing.

## 1. Where the current limits are

| Limit | Evidence from the project | Effect |
|---|---|---|
| 6 GB VRAM | Only 3-4B-class models fit with room for context | Small models, short context, one model at a time |
| Many vision-model calls | Captions averaged about 2.9 per segment; about 68 segments per video | Thousands of calls for 18 videos; tens of thousands for the full benchmark |
| Long videos | First 18 benchmark videos: 2-17 min, median about 6 min | Segment-level processing is expensive |
| Sequential stages | One GPU, one resident model | Throughput bounded by the slowest stage |
| Reasoning quality | 4B model for claims, adjudication, judging | Weaker than frontier models on multi-step reasoning |
| Frames per comparison | Cannot use the 64+64-frame comparison of the benchmark's reference pipeline | Results are not comparable to published frontier-model numbers |

## 2. Scale without new hardware (do these first)

1. **Caption only what matters.** Run a cheap pre-trigger (speech, on-screen text, image-embedding
   discontinuity) *before* captioning, then caption only suspicious segments. This can reduce
   vision-model calls by far more than any hardware upgrade.
2. **Coarser segments for long videos** (for example 6-10 s minimum, 30 s maximum). Pick them with
   `scripts/segmentation_sweep.py`.
3. **Fewer keyframes per segment** (1, or 2 for long segments).
4. **Model cascade:** a small model (`qwen3.5:2b`) as a gate, the 4B model only for segments the gate passes.
5. **Cache and resume everything** (already implemented), and never recompute upstream stages after a
   downstream tweak.
6. **Cap retrieval:** limit rounds, results per query and pages fetched; cache every search.
7. **Overlap CPU and GPU work:** OCR, shot detection and keyframes are CPU stages and can run while the
   GPU stage of another video batch is busy.

## 3. Hardware tiers

Rule of thumb: 4-bit model weights need roughly 0.5-0.6 GB per billion parameters, plus memory for the
context cache and the vision encoder.

| Tier | Example hardware | Models that become practical | What it enables |
|---|---|---|---|
| **0 (now)** | Laptop GPU, 6 GB | 2-4B vision-language models | The current pipeline, single model at a time |
| **1** | 12-16 GB GPU | 8-9B models comfortably; larger Whisper models | Better captions and reasoning; VLM and ASR can stay loaded together; longer context |
| **2** | 24 GB GPU (or unified-memory workstation) | About 30B-class dense or mixture-of-experts models at 4-bit | Strong local reasoning for claims, evidence classification and adjudication; more frames per comparison |
| **3** | 48-80 GB (workstation or cloud A100/H100-class) | 70B-class models; high-throughput servers such as vLLM | Batched inference across many videos; approximates the frontier-model setup of published baselines |
| **4** | Multi-GPU node / small cluster | Fine-tuning (LoRA) and the largest open models | Training task-specific classifiers; whole-benchmark sweeps and ablation grids |

Also scale system RAM (32-64 GB) and fast SSD storage: proxies, frames, keyframes and caches grow with
the number of videos.

### What each step up changes in the pipeline
- **More frames per call:** the text-first cascade exists because 64+64 frames per comparison do not
  fit in 6 GB. With 24 GB or more, the benchmark's own frame budget (64 frames per side at 480p) becomes
  possible and gives a like-for-like comparison with published results.
- **Larger context:** whole-video text summaries and many retrieved documents fit in one adjudication
  prompt, reducing the need for aggressive truncation.
- **Concurrency:** parallel requests (`OLLAMA_NUM_PARALLEL` or a vLLM server) raise throughput
  several-fold on bigger GPUs; on 6 GB they mostly cost memory.
- **Quality:** larger models are generally better at structured output, OCR transcription and
  cross-frame reasoning. The size of the gain on *this* task has to be measured, not assumed.

## 4. Using hosted model APIs

### Where an API helps most
| Pipeline part | Why |
|---|---|
| **Evaluation judging** (matching predicted forgery points to ground truth) | The benchmark itself uses three frontier LLM judges; a 4B local judge is noisier |
| **Adjudication and explanation** | Hardest reasoning, relatively few calls (only triggered segments) |
| **Cross-video comparison** (comparing the input video with a retrieved source) | Needs many frames and strong visual reasoning |
| **Labelling a dev set** for distillation or calibration | A strong model can create training labels for a small local one |

### Where to stay local
ASR, OCR, shot detection, keyframes, captions and embeddings: high volume, low difficulty, and the
data never leaves the machine.

### Recommended design: hybrid with a provider abstraction
```python
class LLMBackend(Protocol):
    def complete_json(self, prompt: str, images: list[bytes], schema: dict, **opts) -> dict: ...

# backends: OllamaBackend (local), OpenAICompatibleBackend (any hosted or self-hosted server),
#           AnthropicBackend, GeminiBackend
```
Each stage takes its backend from the config (`captions.backend`, `trigger.backend`,
`adjudication.backend`), so you can move one stage to an API without touching the others, and report
local-only and hybrid results separately.

### Cost and reliability controls
- Send only triggered segments; cache every request and response (key = backend, model id, prompt
  version, inputs).
- Start with a cheap model and escalate only on low confidence.
- Log token counts and cost per stage (this also fills the efficiency metric).
- **Reproducibility:** hosted models change over time. Record the exact model id and date, store raw
  outputs, and set temperature to 0. Do not claim exact reproduction.
- **Data terms:** the benchmark is licensed for non-commercial research. Check the dataset license and the
  provider's terms before uploading videos or frames.
- **Fair comparison:** never mix local and API results in one table row. Label them clearly.

## 5. Scaling retrieval (planned stages)
- Keep search behind a cache (the earlier starter kit already has a SQLite response cache).
- Use API-based search for breadth; store retrieved pages and video metadata in your own index (FAISS) so
  later runs do not repeat searches.
- Respect platform terms and rate limits; do not download media you are not permitted to process.
- Source videos may disappear: archive what you retrieve (within the dataset license) and log collection dates.
- Retrieval rank and popularity are never evidence of truth; keep the provenance of every item.

## 6. Scaling the data
- **More benchmarks and languages:** extend beyond one English-centric benchmark to other platforms and
  languages; this needs multilingual OCR/ASR checks and extended cue lexicons.
- **Authentic negatives:** use the source videos as matched negatives, so classification and abstention
  can be evaluated.
- **Annotated spans:** annotate manipulated time spans on a subset (needed for localization metrics).
- **Active learning:** prioritise annotating segments where the trigger is uncertain.
- **Human review loop** for production-like use; automated verdicts alone are not reliable enough.

## 7. Software changes needed at larger scale

| Today | At 10x-100x |
|---|---|
| JSON files per video | A database (SQLite -> Postgres) plus object storage for media |
| One process, stage-major loop | A job queue with workers per GPU; resumable and parallel |
| Local paths | Config-driven storage roots; containerised environment (Docker + CUDA) |
| Manual runs | Experiment tracking (MLflow or Weights & Biases), pinned dependencies, CI running the test suite |
| Ollama only | Optional vLLM/SGLang server for throughput, behind the same backend interface |

## 8. Capacity planning
Use this to estimate cost before launching a run (replace the values with your measurements):

```python
def estimate(videos, minutes_per_video, seg_len_s, keyframes_per_seg, s_per_caption,
             triggered_fraction=1.0):
    segments = videos * minutes_per_video * 60 / seg_len_s
    captions = segments * keyframes_per_seg * triggered_fraction
    return {"segments": round(segments), "captions": round(captions),
            "caption_hours": round(captions * s_per_caption / 3600, 1)}

# measured so far: 18 videos, ~7.4 min each, ~6.5 s segments, ~2.9 captions per segment
print(estimate(222, 7.4, 6.5, 2.9, s_per_caption=SECONDS_YOU_MEASURED))
print(estimate(222, 7.4, 20, 1, s_per_caption=SECONDS_YOU_MEASURED, triggered_fraction=0.3))
```
Comparing the two calls shows how much segment size, keyframe count and caption-after-trigger save
before hardware is even considered. The full-benchmark figure assumes the other 204 videos resemble the
first 18, which is not yet known.

## 9. What scaling will not fix
- **Missing data:** no negatives, no time annotations, no segment-level labels, small sample size.
- **AI-generated content:** the benchmark paper reports near-zero video-level accuracy on AI-generated
  manipulations even for frontier models; bigger models are not guaranteed to solve it.
- **Retrieval limits:** if the source video is not findable, no model can compare against it.
- **Evaluation noise:** LLM judges add bias; validate against human labels on a sample.
- **Claim-only triggering:** structural edits contain no checkable claim, so trigger design, not model
  size, is the issue.

## 10. Suggested roadmap
1. **Phase A (software only):** pre-trigger before captions, coarser segments, model cascade, retrieval cache.
2. **Phase B (small spend):** run the hardest stages (adjudication, judge) on an API; keep ASR/OCR/captions local.
3. **Phase C (hardware):** a 24 GB GPU or rented cloud GPU for larger local models and benchmark-style frame budgets.
4. **Phase D (scale-out):** job queue, database, multi-GPU, fine-tune small classifiers on labels
   produced by the strongest model.

Decide each phase from measurements: record time per stage, calls per video and quality on a dev
split before and after every change.