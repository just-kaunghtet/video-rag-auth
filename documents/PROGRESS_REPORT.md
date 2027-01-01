# Progress report

**Project:** `vidauth` — local, retrieval-augmented video claim authentication  
**Repository:** `just-kaunghtet/video-rag-auth`  
**Report date:** 2 January 2027

## 1. Executive summary

The project has working baselines through claim-level adjudication:

1. Video I/O and caching.
2. Shots, ASR, OCR and temporal segmentation.
3. Keyframes, captions, typed records and embeddings.
4. Segment-level evidence triggering.
5. Source-grounded claim candidates with modality and time provenance.
6. Local SQLite FTS5 evidence retrieval with corpus hashing.
7. Optional Ollama support/refute/irrelevant/unknown classification.
8. Curator-grouped duplicate suppression and claim-level evidence aggregation.
9. Grouped evaluation manifests and dev-only calibration/abstention tooling.

The default evidence corpus is empty. Relation classification is disabled by default. The 18-video
evaluation manifest has no reviewed labels, authentic negatives or manipulated spans. Consequently,
no source-backed claims, calibrated decisions or accuracy results have been produced. Existing cached
records predate source-fingerprint hashing and are stale under the current cache contract.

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
| Claims | Implemented as unverified candidates |
| Local retrieval | Implemented; corpus not populated |
| Relations | Implemented; optional local model, disabled by default |
| Claim adjudication | Implemented with conservative source grouping |
| Calibration/abstention | Implemented; no fitted artifact without reviewed dev data |
| Narrative explanations | Planned |
| Metrics/baselines/ablations | Planned |

The package exposes `vidauth run`, `status`, `report`, `check-model`, `triggers`, `evidence`,
`relations` and `adjudication` commands.

## 3. Cache measurements

The legacy local cache snapshot contains 18 videos:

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

These totals describe the pre-source-fingerprint cache snapshot. Current status treats these records
as stale until rerun under the new source-aware hashes.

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
- Source-video SHA-256 and evidence-corpus hashes in downstream cache invalidation.
- Missing and stale stage prerequisites rejected before execution.
- Stage-major scheduling for predictable GPU memory.
- Per-video failure isolation and a repeated-failure guard.
- Typed Pydantic records across stage boundaries.
- Synthetic and stand-in tests for core logic.
- Synthetic Ollama server tests for JSON and endpoint behavior.
- Segmentation sweep and trigger review/evaluation scripts.
- Status and coverage reports for long batch runs.
- Deterministic group-level train/dev/test manifest generation and annotation validation.
- Dev-only Platt calibration with disjoint fit/policy groups and group-level empirical risk thresholds.

## 6. Engineering verification

The repository virtual environment was rebuilt with Python 3.12. CI is configured to install FFmpeg
and run pytest. The latest local suite result is 78 passed and 1 skipped. Tests use synthetic media
and stand-in models. They validate code behavior but do not measure real model quality.

## 7. Main findings

1. **The benchmark videos are not short clips.** Their median duration is about six minutes. A 3–15
   second segment grid produces 68 segments per video on average.
2. **All cached videos contain OCR output.** Both ASR and OCR are available as standard pipeline inputs.
3. **The benchmark is expensive to process.** The cache contains 3,477 frame-caption items. Caption
   only suspicious segments or use a coarser segmentation grid for future full-benchmark runs.
4. **LLM trigger calls are capped.** The default configuration judged 417 segments but remains bounded
   by heuristic candidates and `llm_max_per_video`.
5. **The downstream stages are baselines.** Retrieval is lexical, relation classification is an
   optional local-model judgment, and adjudication is claim-level. None emits a video verdict.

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

1. Annotate the existing manifest and add approved authentic negatives.
2. Set source groups for syndicated or derived clips before freezing splits.
3. Label claim outcomes and evidence relations on development data.
4. Keep test labels sealed until the protocol is frozen.

### Phase B: Evidence quality

1. Populate the local corpus with permitted evidence and origin groups.
2. Validate candidate atomicity and relation labels with blinded human review.
3. Measure lexical retrieval recall against reviewed evidence matches.

### Phase C: System completeness

1. Add visual and source-video retrieval.
2. Generate cited narrative explanations with segment and source intervals.
3. Add a human review interface for uncertain or conflicting claims.

### Phase D: Evaluation

1. Fit the probability map and select abstention thresholds on disjoint development groups.
2. Freeze the protocol before evaluating on held-out test groups.
3. Run video-only, whole-video and segment-level retrieval baselines.
4. Report retrieval, relation, localization, selective risk and efficiency metrics.
5. Run trigger, segment-length and provenance ablations with human error analysis.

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

No calibrated final verdict exists. Trigger output and claim-level adjudication must not be presented
as video authentication. Retrieved evidence and local-model classifications can be wrong and require
human review before real-world use.
