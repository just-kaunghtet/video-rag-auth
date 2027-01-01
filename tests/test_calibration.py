import pytest

from vidauth.evaluation.calibration import fit_calibrator, selective_decision
from vidauth.schemas import CalibrationObservation


def _observations():
    rows = []
    for index in range(20):
        rows.append(CalibrationObservation(
            claim_id=f"negative-{index}", group_id=f"negative-video-{index}",
            raw_score=0.05 + index * 0.015, label=0, split="dev", adjudicated=True,
        ))
        rows.append(CalibrationObservation(
            claim_id=f"positive-{index}", group_id=f"positive-video-{index}",
            raw_score=0.65 + index * 0.015, label=1, split="dev", adjudicated=True,
        ))
    return rows


def test_calibrator_fits_and_produces_risk_limited_selective_decisions():
    rows = _observations()
    artifact = fit_calibrator(rows[:20], rows[20:], target_risk=0.1, min_groups=10)

    assert artifact.n_observations == 40
    assert artifact.n_groups == 40
    assert artifact.n_fit_groups == artifact.n_policy_groups == 20
    assert len(artifact.dev_data_sha256) == 64
    assert artifact.positive_threshold is not None
    assert artifact.negative_threshold is not None
    assert selective_decision("high", 0.9, artifact).decision == "positive"
    assert selective_decision("low", 0.1, artifact).decision == "negative"
    assert selective_decision("uncertain", 0.5, artifact).decision == "abstain"


def test_calibrator_rejects_test_split_observations():
    observations = _observations()
    observations[-1] = observations[-1].model_copy(update={"split": "test"})

    with pytest.raises(ValueError, match="development observations only"):
        fit_calibrator(observations[:20], observations[20:], min_groups=10)


def test_calibrator_rejects_unadjudicated_observations():
    observations = _observations()
    observations[0] = observations[0].model_copy(update={"adjudicated": False})

    with pytest.raises(ValueError, match="must be adjudicated"):
        fit_calibrator(observations[:20], observations[20:], min_groups=10)


def test_calibrator_requires_both_classes_and_independent_groups():
    rows = _observations()
    positive_only = [row for row in rows if row.label == 1]
    negative_only = [row for row in rows if row.label == 0]

    with pytest.raises(ValueError, match="positive and negative labels"):
        fit_calibrator(positive_only, negative_only, min_groups=10)
    with pytest.raises(ValueError, match="independent groups"):
        fit_calibrator(rows[:4], rows[4:24], min_groups=10)


def test_calibrator_keeps_abstention_when_no_threshold_meets_target_risk():
    rows = [CalibrationObservation(
        claim_id=f"c{i}", group_id=f"g{i}", raw_score=0.5,
        label=i % 2, split="dev", adjudicated=True,
    ) for i in range(20)]

    artifact = fit_calibrator(rows[:10], rows[10:], target_risk=0.05, min_groups=5)

    assert artifact.positive_threshold is None
    assert artifact.negative_threshold is None
    assert selective_decision("c", 0.5, artifact).decision == "abstain"


def test_calibrator_rejects_overlap_between_fit_and_policy_groups():
    rows = _observations()
    fit = rows[:20]
    policy = [rows[0]] + rows[20:]

    with pytest.raises(ValueError, match="groups overlap"):
        fit_calibrator(fit, policy, min_groups=10)
