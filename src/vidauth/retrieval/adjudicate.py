"""Conservative claim-level evidence aggregation with explicit conflict states."""
from __future__ import annotations

from ..config import AdjudicationConfig
from ..schemas import AdjudicationResult, ClaimDecision, RelationResult


def _noisy_or(values: list[float]) -> float:
    remaining = 1.0
    for value in values:
        remaining *= 1.0 - value
    return round(1.0 - remaining, 4)


def adjudicate_claim_relations(result: RelationResult,
                               cfg: AdjudicationConfig) -> AdjudicationResult:
    decisions = []
    for claim in result.claims:
        eligible = [relation for relation in claim.relations
                    if relation.counts_as_independent
                    and relation.confidence >= cfg.relation_confidence]
        supporting = {relation.source_group_id for relation in eligible if relation.label == "support"}
        refuting = {relation.source_group_id for relation in eligible if relation.label == "refute"}
        support_score = _noisy_or([r.confidence for r in eligible if r.label == "support"])
        refute_score = _noisy_or([r.confidence for r in eligible if r.label == "refute"])
        supported_enough = len(supporting) >= cfg.min_support_groups
        refuted_enough = len(refuting) >= cfg.min_refute_groups
        if supported_enough and refuted_enough:
            decision = "conflicted"
        elif supported_enough:
            decision = "supported"
        elif refuted_enough:
            decision = "refuted"
        else:
            decision = "insufficient"
        raw_score = round(max(0.0, min(1.0, 0.5 + (support_score - refute_score) / 2)), 4)
        if decision == "conflicted":
            rationale = "Independent high-confidence sources support and refute the claim."
        elif decision == "supported":
            rationale = "Support threshold met by distinct curator-grouped sources."
        elif decision == "refuted":
            rationale = "Refutation threshold met by distinct curator-grouped sources."
        else:
            rationale = "Insufficient independent high-confidence evidence for a claim decision."
        decisions.append(ClaimDecision(
            claim_id=claim.claim_id, decision=decision, support_score=support_score,
            refute_score=refute_score, raw_truth_score=raw_score,
            supporting_groups=sorted(supporting), refuting_groups=sorted(refuting),
            rationale=rationale,
        ))
    return AdjudicationResult(video_id=result.video_id, claims=decisions)
