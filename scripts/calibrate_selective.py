#!/usr/bin/env python
"""Fit a dev-only claim-score calibrator and abstention thresholds."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vidauth.evaluation.calibration import fit_calibrator
from vidauth.schemas import CalibrationObservation


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-observations", required=True,
                        help="JSONL used to fit the calibrator, development split only")
    parser.add_argument("--policy-observations", required=True,
                        help="disjoint JSONL used to select thresholds, development split only")
    parser.add_argument("--out", default="data/evaluation/calibration.json")
    parser.add_argument("--target-risk", type=float, default=0.1)
    parser.add_argument("--min-groups", type=int, default=10)
    args = parser.parse_args()
    def read_observations(path: str) -> list[CalibrationObservation]:
        rows = []
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                if line.strip():
                    try:
                        rows.append(CalibrationObservation.model_validate_json(line))
                    except Exception as error:
                        raise ValueError(f"Invalid calibration observation at {path}:{line_no}: {error}") from error
        return rows

    artifact = fit_calibrator(
        read_observations(args.fit_observations), read_observations(args.policy_observations),
        target_risk=args.target_risk, min_groups=args.min_groups,
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(output), "observations": artifact.n_observations,
        "groups": artifact.n_groups, "fit_groups": artifact.n_fit_groups,
        "policy_groups": artifact.n_policy_groups, "target_risk": artifact.target_risk,
        "positive_threshold": artifact.positive_threshold,
        "negative_threshold": artifact.negative_threshold,
        "dev_data_sha256": artifact.dev_data_sha256,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
