"""Dev-only Platt calibration and risk-limited selective prediction."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone

import numpy as np

from ..schemas import CalibrationArtifact, CalibrationObservation, SelectiveClaimDecision


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -35.0, 35.0)))


def fit_calibrator(fit_observations: list[CalibrationObservation],
                   policy_observations: list[CalibrationObservation],
                   target_risk: float = 0.1, min_groups: int = 10) -> CalibrationArtifact:
    if not 0.0 < target_risk < 0.5:
        raise ValueError("target_risk must be greater than 0 and less than 0.5")
    if min_groups < 1:
        raise ValueError("min_groups must be at least 1")
    observations = fit_observations + policy_observations
    if any(row.split != "dev" for row in observations):
        raise ValueError("calibration may use development observations only")
    if any(not row.adjudicated for row in observations):
        raise ValueError("all calibration observations must be adjudicated")
    fit_groups = {row.group_id for row in fit_observations}
    policy_groups = {row.group_id for row in policy_observations}
    overlap = fit_groups & policy_groups
    if overlap:
        raise ValueError(f"calibration-fit and threshold-policy groups overlap: {', '.join(sorted(overlap))}")
    if len(fit_groups) < min_groups or len(policy_groups) < min_groups:
        raise ValueError(
            f"need at least {min_groups} independent groups in each dev subset, "
            f"got fit={len(fit_groups)}, policy={len(policy_groups)}"
        )
    labels = np.asarray([row.label for row in fit_observations], dtype=np.float64)
    if len(np.unique(labels)) < 2:
        raise ValueError("calibration data must contain positive and negative labels")

    scores = np.asarray([row.raw_score for row in fit_observations], dtype=np.float64)
    x = np.column_stack((np.ones_like(scores), scores))
    beta = np.array([0.0, 1.0], dtype=np.float64)
    regularizer = np.diag([1e-6, 1e-4])
    for _ in range(100):
        probabilities = _sigmoid(x @ beta)
        gradient = x.T @ (probabilities - labels) + regularizer @ beta
        weights = np.maximum(probabilities * (1.0 - probabilities), 1e-8)
        hessian = x.T @ (weights[:, None] * x) + regularizer
        delta = np.linalg.solve(hessian, gradient)
        beta -= delta
        if float(np.max(np.abs(delta))) < 1e-8:
            break

    policy_scores = np.asarray([row.raw_score for row in policy_observations], dtype=np.float64)
    policy_x = np.column_stack((np.ones_like(policy_scores), policy_scores))
    calibrated = _sigmoid(policy_x @ beta)
    positive_threshold = _select_threshold(policy_observations, calibrated, positive=True,
                                           target_risk=target_risk, min_groups=min_groups)
    negative_threshold = _select_threshold(policy_observations, calibrated, positive=False,
                                           target_risk=target_risk, min_groups=min_groups)
    payload = {
        "fit": [row.model_dump(mode="json") for row in fit_observations],
        "policy": [row.model_dump(mode="json") for row in policy_observations],
    }
    data_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return CalibrationArtifact(
        intercept=float(beta[0]), slope=float(beta[1]),
        positive_threshold=positive_threshold, negative_threshold=negative_threshold,
        target_risk=target_risk, min_groups=min_groups,
        n_observations=len(observations), n_groups=len(fit_groups | policy_groups),
        n_fit_groups=len(fit_groups), n_policy_groups=len(policy_groups), dev_data_sha256=data_hash,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def _select_threshold(observations: list[CalibrationObservation], probabilities: np.ndarray,
                      positive: bool, target_risk: float, min_groups: int) -> float | None:
    eligible = [i for i, p in enumerate(probabilities) if p >= 0.5] if positive else [
        i for i, p in enumerate(probabilities) if p <= 0.5
    ]
    candidates = sorted({float(probabilities[i]) for i in eligible}, reverse=positive)
    best_threshold = None
    best_group_count = -1
    for threshold in candidates:
        accepted = [i for i in eligible if (probabilities[i] >= threshold if positive
                                             else probabilities[i] <= threshold)]
        group_errors: dict[str, bool] = {}
        for idx in accepted:
            row = observations[idx]
            group_errors[row.group_id] = group_errors.get(row.group_id, False) or (
                row.label != int(positive)
            )
        n_groups = len(group_errors)
        if n_groups < min_groups:
            continue
        group_risk = sum(group_errors.values()) / n_groups
        if group_risk > target_risk:
            continue
        if n_groups > best_group_count or (
            n_groups == best_group_count and best_threshold is not None
            and (threshold > best_threshold if positive else threshold < best_threshold)
        ):
            best_threshold = threshold
            best_group_count = n_groups
    return best_threshold


def apply_calibrator(raw_score: float, artifact: CalibrationArtifact) -> float:
    return float(_sigmoid(np.asarray([artifact.intercept + artifact.slope * raw_score]))[0])


def selective_decision(claim_id: str, raw_score: float,
                       artifact: CalibrationArtifact) -> SelectiveClaimDecision:
    probability = round(apply_calibrator(raw_score, artifact), 6)
    if artifact.positive_threshold is not None and probability >= artifact.positive_threshold:
        return SelectiveClaimDecision(claim_id=claim_id, probability=probability,
                                      decision="positive", reason="dev risk threshold met")
    if artifact.negative_threshold is not None and probability <= artifact.negative_threshold:
        return SelectiveClaimDecision(claim_id=claim_id, probability=probability,
                                      decision="negative", reason="dev risk threshold met")
    return SelectiveClaimDecision(claim_id=claim_id, probability=probability,
                                  decision="abstain", reason="outside calibrated dev thresholds")
