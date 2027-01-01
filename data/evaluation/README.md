# Evaluation manifest

`manifest.jsonl` records local video paths, SHA-256 hashes, durations and deterministic
train/dev/test assignments. It currently contains 18 unreviewed EVID-Bench videos, split 11/4/3. It
does not contain authentic negatives, labels or manipulated-span annotations, so it
cannot support accuracy, calibration or abstention claims yet.

Each line is one `EvaluationSample` JSON object. Review the video independently of
the trigger output, then fill `label`, `annotation_source`, `annotation_status`,
`rights_status` and `original_source_url`. For manipulated videos, add each verified
span as `{ "start": 12.0, "end": 18.5, "label": "manipulated_content" }`. Authentic
videos must have no manipulated spans. `adjudicated` manipulated samples require at
least one span.

Set `source_group_id` for videos derived from, syndicated from or otherwise dependent
on the same original item. Duplicate files are grouped automatically by SHA-256. The
current assignments only group exact duplicate files because source groups are unreviewed.
Recreate the deterministic grouped assignment after adding source groups and annotations with:

```powershell
python scripts/prepare_evaluation_manifest.py --assign-splits
```

Keep all threshold selection and calibration on `dev`. Use `test` once for the frozen
final protocol. The split validator rejects source groups assigned across splits.
The initial manifest paths refer to local files and may need updating on another host.

Claim-score calibration requires separately reviewed claim-level outcomes. A JSONL
observation contains `claim_id`, `group_id`, `raw_score`, binary `label`,
`split: "dev"` and `adjudicated: true`. Supply disjoint groups for fitting and
threshold selection with `scripts/calibrate_selective.py --fit-observations
<fit.jsonl> --policy-observations <policy.jsonl>`. The command rejects test-split,
unadjudicated and overlapping groups, requires both labels for fitting, and records
the development-data hash and group-level empirical risk thresholds. The default requires
at least ten independent groups in each subset, so the current four-video dev split cannot
produce a calibration artifact.
