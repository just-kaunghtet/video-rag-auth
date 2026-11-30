# Progress report: retrieval-augmented authentication of videos on local hardware

**Student:** [your name]  **Supervisor:** [professor]  **Date:** [date]
**Project repository:** `vidauth`

## 1. Summary

The project builds a pipeline that decides which parts of a video need external evidence, retrieves
and classifies that evidence, and then either gives a calibrated judgment with an explanation or
**abstains**. Everything runs locally on a laptop GPU with 6 GB of memory.

**Where we are:** the first two of sixteen planned steps (video processing and temporal segmentation)
are complete and have been run on 18 benchmark videos. Draft code exists for the next two steps
(per-segment records and the evidence trigger). The evidence retrieval, judgment, calibration and
evaluation stages are not built yet. **No accuracy results exist yet.** The numbers in this report
describe the data and the pipeline's behaviour, not detection performance.

## 2. Motivation and research question

Some video misinformation cannot be detected from the video alone: authentic footage can be cut, reordered,
spliced from several sources, or modified with generated content. The benchmark used here (EVID-Bench,
arXiv 2606.04098) reports that its best evaluated system reached 61.43% point-level and 43.24%
video-level accuracy, with AI-generated manipulations close to zero at video level.

**Research question:** does *segment-level* evidence retrieval with *provenance-aware adjudication,
calibration and abstention* give more reliable and better-explained judgments than a video-only model,
whole-video retrieval, or iterative external search, when run on modest local hardware?

## 3. Approach

```mermaid
flowchart TD
    A[Input video] --> B[Probe + proxy + audio]
    B --> C[Shots + speech + on-screen text]
    C --> D[Temporal segments]
    D --> E[Keyframes, captions, per-segment records]
    E --> F{Needs external evidence?}
    F -- no --> M[Non-triggered segment]
    F -- yes --> G[Verifiable claim]
    G --> H[Text + visual retrieval]
    H --> I[Support / refute / irrelevant]
    I --> J[Provenance-aware adjudication]
    J --> K{Sufficient evidence?}
    K -- yes --> N[Calibrated judgment]
    K -- no --> O[Abstain]
    M --> P[Explanation with evidence]
    N --> P
    O --> P
```

Design principles: observation is separated from inference, retrieval rank is never treated as evidence of
truth, a video-level verdict is only issued after retrieval and calibration, and abstention is a first-class
outcome. Every intermediate result is cached with the parameters that produced it.

## 4. Progress to date

| Step | Component | Status |
|---|---|---|
| 1 | Video discovery, probing, normalisation, parameter-hashed cache | **Complete** |
| 2 | Shot detection, speech recognition, on-screen text recognition, hybrid segmentation | **Complete** |
| 3 | Keyframes, observation-only captions, per-segment records, embeddings | Draft code, partially run |
| 4 | Segment-level evidence trigger | Draft code, run on 2 videos, not evaluated |
| 5-12 | Claims, retrieval, evidence classification, adjudication, sufficiency, calibration, explanation, integration | Planned |
| 13-16 | Baselines, metrics, ablations, error analysis | Planned |

Engineering outcomes so far:
- A reproducible, resumable pipeline: results are cached per video and invalidated automatically when a
  parameter changes.
- An automated test suite (more than 90 tests) using synthetic videos and stand-in models. It checks the
  data flow, not model quality.
- A local model stack on 6 GB: faster-whisper (speech), RapidOCR (on-screen text), PySceneDetect (shots),
  and `qwen3.5:4b` through Ollama (captions and reasoning). The model was chosen after comparing
  published benchmark summaries; it has not yet been compared with alternatives on this task.

## 5. Preliminary measurements

These are properties of the first 18 benchmark videos and of the pipeline's behaviour. They are **not**
detection results. [Update these figures after the current OCR and segmentation runs finish.]

| Measurement | Value |
|---|---|
| Videos processed | 18 (all with an audio track) |
| Duration | 2.2-17.0 min each; median 6.1 min; total 133 min |
| Shots detected | 1,372 in total (mean 76 per video; range 17-415) |
| Segments with default settings (3-15 s) | 1,222 in total (mean 68 per video; mean length 6.5 s) |
| Speech recognition | Completed for 18/18; no speech detected in 3; low confidence in 1 |
| On-screen text recognition | Completed for 5/18 at the time of the report; all 5 contain subtitles; the rest are being run |
| Captions | 757 generated for 265 segments (2.9 per segment); 4 failed schema validation (0.5%) |
| Evidence trigger | Executed on 2 videos; qualitative inspection pending |

### What these measurements taught us
1. **The videos are much longer than "short-form".** With default settings the pipeline produces about
   68 segments per video, far more than the 3-5 ground-truth forgery points per video. Segment length
   must be increased, and captioning must be restricted to suspicious segments, otherwise cost grows
   to tens of thousands of model calls for the full benchmark.
2. **Speech is usually present and recognised;** on-screen subtitles appear in every video checked so far,
   so both modalities are worth keeping.
3. **Structured model output is reliable in practice (0.5% failures)** after working around an Ollama
   issue in which the requested JSON schema can be ignored for this model family.
4. **Two videos have unusually high shot counts** (up to 24-34 per minute); these need manual inspection
   to decide whether the cut threshold needs adjusting.

### What cannot be claimed yet
No point-level or video-level accuracy, no retrieval quality, no calibration or abstention results, and
no comparison with the baselines. Results from a 4B local model will not be comparable with the
frontier-model numbers in the benchmark paper, and will be reported separately.

## 6. Challenges and risks

| Risk | Plan |
|---|---|
| Dataset has only manipulated videos | Use the referenced source videos as authentic negatives |
| No time-span annotations | Annotate manipulated spans on a subset for localisation metrics |
| Only 222 videos (about 4 per type and topic) | Report per-type results with caution; consider additional data |
| Structural forgeries contain no checkable claim | Trigger uses cross-segment discontinuity and source-change cues, not claims alone |
| AI-generated manipulations are hard for all systems | Report separately; do not over-claim |
| Small local model limits reasoning quality | Cascade of models; optional hybrid evaluation with a hosted model (see scaling document) |
| Source videos may disappear and web search drifts | Archive retrieved evidence within license terms; log collection dates |
| LLM-based evaluation can be biased | Validate the judge against human labels on a sample |

## 7. Further work (indicative plan; adjust to the thesis timeline)

| Phase | Weeks | Work | Deliverable |
|---|---|---|---|
| 1 | 1-2 | Finish OCR on all videos; choose segment length from a sweep; reduce captioning cost; caption only suspicious segments; EVID-Bench loader, stratified dev/test split | Cached records for the working subset; data loader and split files |
| 2 | 2-3 | Annotate manipulated spans on a subset; authentic negatives from source videos | Annotated development set |
| 3 | 3-5 | Evidence trigger evaluation; claim generation; text and visual retrieval with caching | Retrieval working end to end on a few videos |
| 4 | 5-7 | Evidence relation classification; provenance-aware adjudication; sufficiency and conflict assessment | Judgments with cited evidence |
| 5 | 7-9 | Calibration and abstention on the dev split; explanation generation | Calibrated system with risk-coverage curve |
| 6 | 9-11 | Baselines on the same backbone; full evaluation; ablations; error analysis | Results tables |
| 7 | 11-12 | Write-up | Thesis chapter / paper draft |

## 8. Evaluation plan

- **Systems compared (same backbone and budget):** video-only model; whole-video retrieval; iterative
  external search; proposed segment-level approach.
- **Metrics:** classification (accuracy, macro-F1, false-positive rate on authentic negatives); retrieval
  (recall@k, nDCG); temporal localisation (IoU/F1 against annotated spans); calibration (ECE, Brier score,
  selective accuracy, risk-coverage); efficiency (latency, calls and cost per video).
- **Benchmark metrics:** point-level and video-level accuracy with an LLM judge validated against human
  labels on a sample.
- **Ablations:** remove the trigger gate, use whole-video instead of segment-level retrieval, remove
  provenance weighting, remove abstention.
- **Hypotheses to test:** (1) segment-level retrieval improves point-level accuracy over whole-video
  retrieval; (2) abstention improves selective accuracy; (3) provenance-aware weighting reduces errors
  from duplicated or circular sources.
- **Protocol:** thresholds and prompts are tuned on the development split only; the test split stays
  frozen until the final run.

## 9. Future expansion

- **Larger models and hardware:** a 24 GB GPU or hosted models would allow the benchmark's own frame
  budget and stronger reasoning, enabling like-for-like comparison with published results (see the scaling document).
- **Hybrid deployment:** local models for high-volume stages, a hosted model only for hard adjudication
  and judging.
- **More data and languages:** additional benchmarks, platforms and languages; multilingual OCR and ASR checks.
- **Learning components:** fine-tune small classifiers for the trigger and evidence-relation steps using
  labels from a strong model (distillation).
- **Human-in-the-loop tool:** show triggered segments, retrieved evidence and the explanation for review.
- **Broader manipulation types:** audio manipulation and cross-modal inconsistencies.

## 10. Questions for discussion

1. **Scope:** the benchmark videos are 2-17 minutes long, not short clips. Should the thesis restrict itself
   to videos below a length limit, or treat them as general videos?
2. **Annotation:** is there capacity for me (or others) to annotate manipulated time spans on a subset,
   and how many videos are enough?
3. **Compute:** is access to a larger GPU or an API budget possible for the evaluation and judging stages?
4. **Comparability:** is a local-only evaluation sufficient, or should a hosted-model comparison be included?
5. **Priorities:** should evaluation focus on the editing manipulations, where retrieval helps most, or
   include the AI-generated types, where all systems struggle?

## 11. Reproducibility and responsible use

- Parameters, model tags and software versions are recorded; decoding uses temperature 0; the test split
  is held out. A cache replay fixes the retrieved evidence but not model outputs unless the model and
  prompts are also fixed.
- Experiments will be described as an adapted implementation, not an exact reproduction of the benchmark's pipeline.
- The dataset is released for non-commercial research (CC BY-NC-SA 4.0). Automated verdicts on real
  content can be wrong and must not be used for moderation or accusations without human review.

## 12. References

- EVID-Bench: *When Seeing Is Not Believing: A Benchmark for Search-Grounded Video Misinformation Detection*,
  arXiv:2606.04098 (2 June 2026).