# Progress report

**Project:** `vidauth` — local, retrieval-augmented video claim authentication  
**Repository:** `just-kaunghtet/video-rag-auth`  
**Report date:** 1 December 2026

## 1. Executive summary

The project now implements Steps 1–4 of a planned sixteen-step pipeline:

1. Video I/O and caching.
2. Shots, ASR, OCR and temporal segmentation.
3. Keyframes, captions, typed records and embeddings.
4. Segment-level evidence triggering.

All 18 locally cached benchmark videos have records through the trigger stage. The remaining work
is claim generation, retrieval, evidence classification, adjudication, calibration, abstention,
explanation and evaluation.

No accuracy or baseline results exist yet. The measurements in this report are cache coverage and
pipeline behavior only.

## 2. Repository state

| Component | State |
|---|---|
| Video discovery/probe/media | Complete |
| Shot detection | Complete |
| ASR | Complete |
| OCR | Complete |
| Hybrid segmentation | Complete |
| Keyframes | Implemented |
| Frame captions | Implemented |
| Segment records | Implemented |
| Embeddings | Implemented |
| Evidence trigger | Implemented, not evaluated |
| Claims/retrieval/adjudication | Planned |
| Calibration/abstention | Planned |
| Metrics/baselines/ablations | Planned |

The package exposes `vidauth run`, `status`, `report`, `check-model` and `triggers` commands.

## 3. Cache measurements

The local cache contains 18 videos:

| Measurement | Value |
|---|---|
| Videos | 18 |
| Total duration | 132.6 minutes |
| Duration range | 2.20–17.03 minutes |
| Median duration | 6.08 minutes |
| Videos with audio | 18/18 |
| Shots detected | 1,372 |
| Median shots per video | 51 |
| Segments | 1,222 |
| Mean segments per video | 67.9 |
| ASR completed | 18/18 |
| OCR completed | 18/18 |
| Keyframes, records and embeddings completed | 18/18 |
| Trigger completed | 18/18 |
| Caption items | 3,477 |
| Caption failures | 56 (1.6%) |
| ASR no-speech flags | 3 videos |
| ASR low-confidence flags | 1 video |

These totals were calculated from the cache in this checkout. The cache may be stale if code,
configuration or upstream records have changed since it was generated.

## 4. Trigger measurements

The trigger summary for the 18 cached results reports:

- 155 triggered segments (12.7% of 1,222);
- median of 9 triggered segments per video;
- 417 segments judged by Ollama;
- 0 recorded LLM errors;
- 119 triggered segments carrying a claim cue;
- 93 carrying a context cue;
- 117 carrying a provenance cue;
- 14 carrying an identity cue.

The cue activity table reports 18.1% claim and 8.4% on-screen cues at or above 0.5, while visual
discontinuity is above 0.5 for 8.6% of segments and topic shift for 3.6%.

These measurements show trigger behavior, not precision or recall. No ground-truth trigger labels
have been used for a final result. The repository includes a blinded review-sheet workflow to create
that development set.

## 5. Engineering progress

- Parameter-hash cache invalidation and atomic JSON writes.
- Stage-major scheduling for predictable GPU memory.
- Per-video failure isolation and a repeated-failure guard.
- Typed Pydantic records across stage boundaries.
- Synthetic and stand-in tests for core logic.
- Synthetic Ollama server tests for JSON and endpoint behavior.
- Segmentation sweep and trigger review/evaluation scripts.
- Status and coverage reports for long batch runs.

## 6. Testing status

The test suite was run with `PYTHONPATH=src`. It reached 51 passing tests and 1 skipped test.
One trigger test currently fails:

```text
test_onscreen_cue_prefers_place_date_and_numbers
```

The implementation returns 0.5 for `London, United Kingdom`, while the test expects 0.9. This is a
current cue-behavior mismatch and is not a report of model accuracy.

## 7. Main findings

1. **The benchmark videos are not short clips.** Their median duration is about six minutes. A 3–15
   second segment grid produces 68 segments per video on average.
2. **All cached videos contain OCR output.** Both ASR and OCR are available as standard pipeline inputs.
3. **The benchmark is expensive to process.** The cache contains 3,477 frame-caption items. Caption
   only suspicious segments or use a coarser segmentation grid for future full-benchmark runs.
4. **LLM trigger calls are capped.** The default configuration judged 417 segments but remains bounded
   by heuristic candidates and `llm_max_per_video`.
5. **The trigger is a ranking gate, not a verdict.** It records evidence cues and trigger decisions but
   does not compare sources or adjudicate a claim.

## 8. Dataset limitations

- EVID-Bench contains manipulated videos but not a matched set of authentic negatives.
- There are no validated time-span annotations.
- There are no segment-level evidence-trigger labels.
- The 222-video benchmark is small for fine-grained claims and per-type/per-topic comparisons.
- Source videos are distributed separately and may disappear or require rights checks.
- Reported benchmark point/video metrics include LLM judging; an independent local implementation
  would require a frozen protocol and human validation.

## 9. Remaining work

### Phase A: Evaluation design

1. Create a held-out development/test split.
2. Annotate manipulated spans on a development subset.
3. Build an authentic-negative set from approved source videos.
4. Label a trigger review set and tune only on development data.

### Phase B: Retrieval and evidence

1. Define atomic claim and evidence schemas.
2. Implement text retrieval with source metadata and cache.
3. Implement visual/source-video retrieval.
4. Classify evidence as support, refute or irrelevant.
5. Implement provenance, independence and duplicate-source handling.

### Phase C: Adjudication

1. Combine evidence and provenance.
2. Measure sufficiency and cross-evidence conflict.
3. Calibrate and select abstention thresholds on development data.
4. Generate explanations with segment and source citations.

### Phase D: Evaluation

1. Run video-only and whole-video retrieval baselines.
2. Run segment-level retrieval on the same backbone and budget.
3. Report classification, retrieval, localization, calibration and efficiency.
4. Run trigger, segment-length, provenance and abstention ablations.
5. Perform human error analysis and document failure modes.

## 10. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| No authentic negatives | High false-positive pressure cannot be measured | Obtain/assemble approved source negatives |
| No segment labels | Trigger quality remains unmeasured | Human-label a stratified subset |
| 4B local model quality | JSON and reasoning may be unreliable | Keep model checks, record errors and compare baselines |
| Small dataset | Per-type claims are unstable | Report uncertainty and combine categories cautiously |
| Retrieval drift | Evidence set changes over time | Archive permitted results and record collection date |
| Source disappearance | Replication becomes harder | Cache metadata and evidence within license terms |
| LLM judge bias | Point-level metrics may be noisy | Human validation and frozen prompts |

## 11. Reproducibility

- Cache parameter hashes and upstream hashes are preserved per record.
- Software, model IDs and decoding settings should be recorded with every run.
- Prompts and thresholds must be frozen per development/test protocol.
- Cache replay does not eliminate LLM or web-result variability.
- Results must be identified as an adapted local implementation, not an exact reproduction.

## 12. Responsible use

No final verdict, calibration or abstention behavior exists yet. Trigger output must not be presented
as authentication. Retrieved evidence or a future verdict may be wrong and must receive human review
before real-world use.
