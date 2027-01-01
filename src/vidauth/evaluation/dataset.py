"""Auditable dataset manifest loading and deterministic group-level splits."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..schemas import EvaluationSample


def load_manifest(path: str | Path) -> list[EvaluationSample]:
    manifest = Path(path)
    samples = []
    seen_ids = set()
    with manifest.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                sample = EvaluationSample.model_validate_json(line)
            except Exception as error:
                raise ValueError(f"Invalid evaluation sample at {manifest}:{line_no}: {error}") from error
            if sample.video_id in seen_ids:
                raise ValueError(f"Duplicate video_id '{sample.video_id}' at {manifest}:{line_no}")
            seen_ids.add(sample.video_id)
            samples.append(sample)
    return samples


def _group(sample: EvaluationSample) -> str:
    return sample.source_group_id.strip().casefold() if sample.source_group_id else sample.sha256.casefold()


def assign_grouped_splits(samples: list[EvaluationSample], seed: int = 17,
                          train_fraction: float = 0.6,
                          dev_fraction: float = 0.2) -> list[EvaluationSample]:
    if not 0 < train_fraction < 1 or not 0 < dev_fraction < 1 or train_fraction + dev_fraction >= 1:
        raise ValueError("train_fraction and dev_fraction must be positive and sum to less than 1")
    groups: dict[str, list[EvaluationSample]] = {}
    for sample in samples:
        groups.setdefault(_group(sample), []).append(sample)
    ordered = sorted(groups, key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest())
    n = len(ordered)
    n_train = round(n * train_fraction)
    n_dev = round(n * dev_fraction)
    if n >= 3:
        n_train = min(n_train, n - 2)
        n_dev = min(n_dev, n - n_train - 1)
    assignment = {}
    for idx, group in enumerate(ordered):
        assignment[group] = "train" if idx < n_train else "dev" if idx < n_train + n_dev else "test"
    return [sample.model_copy(update={"split": assignment[_group(sample)]}) for sample in samples]


def validate_split_isolation(samples: list[EvaluationSample]) -> None:
    split_by_group: dict[str, set[str]] = {}
    for sample in samples:
        if sample.split is not None:
            split_by_group.setdefault(_group(sample), set()).add(sample.split)
    leaked = [group for group, splits in split_by_group.items() if len(splits) > 1]
    if leaked:
        raise ValueError(f"Source groups cross dataset splits: {', '.join(sorted(leaked))}")


def split_summary(samples: list[EvaluationSample]) -> dict:
    validate_split_isolation(samples)
    out = {}
    for split in ("train", "dev", "test"):
        rows = [sample for sample in samples if sample.split == split]
        out[split] = {
            "videos": len(rows),
            "unreviewed": sum(sample.annotation_status == "unreviewed" for sample in rows),
            "authentic": sum(sample.label == "authentic" for sample in rows),
            "manipulated": sum(sample.label == "manipulated" for sample in rows),
            "with_spans": sum(bool(sample.manipulated_spans) for sample in rows),
        }
    return out


def write_manifest(path: str | Path, samples: list[EvaluationSample]) -> None:
    validate_split_isolation(samples)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for sample in samples:
            stream.write(sample.model_dump_json(exclude_none=False) + "\n")
