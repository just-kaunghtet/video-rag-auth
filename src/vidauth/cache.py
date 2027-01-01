"""File-based cache: data/cache/<video_id>/<stage>.json plus binary artifacts.

Every record stores the hash of the parameters (and upstream stages) that
produced it, so changing a config value invalidates exactly what it affects.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def params_hash(d: dict) -> str:
    blob = json.dumps(d, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:12]


def source_fingerprint(path: str | Path) -> str:
    """Return a stable fingerprint for the source file contents."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Cache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # ---- paths
    def video_dir(self, video_id: str) -> Path:
        d = self.root / video_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def artifact(self, video_id: str, name: str) -> Path:
        return self.video_dir(video_id) / name

    def _record_path(self, video_id: str, stage: str) -> Path:
        return self.video_dir(video_id) / f"{stage}.json"

    def video_ids(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and not p.name.startswith("_"))

    # ---- records
    def _read(self, video_id: str, stage: str) -> Optional[dict]:
        p = self._record_path(video_id, stage)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None  # partially written / corrupted -> treat as missing

    def has(self, video_id: str, stage: str, phash: Optional[str] = None) -> bool:
        env = self._read(video_id, stage)
        if env is None:
            return False
        return phash is None or env.get("params_hash") == phash

    def get(self, video_id: str, stage: str, model: Type[T]) -> Optional[T]:
        env = self._read(video_id, stage)
        return None if env is None else model.model_validate(env["data"])

    def require(self, video_id: str, stage: str, model: Type[T]) -> T:
        obj = self.get(video_id, stage, model)
        if obj is None:
            raise RuntimeError(f"Missing upstream stage '{stage}' for video '{video_id}'. Run it first.")
        return obj

    def put(self, video_id: str, stage: str, obj: BaseModel, phash: str) -> Path:
        env = {
            "stage": stage,
            "params_hash": phash,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "data": obj.model_dump(mode="json"),
        }
        path = self._record_path(video_id, stage)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(env, f, ensure_ascii=False, indent=1)
            os.replace(tmp, path)  # atomic: a crash never leaves a half-written record
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
        return path

    def log_error(self, video_id: str, stage: str, message: str) -> None:
        rec = {"time": datetime.now(timezone.utc).isoformat(), "video_id": video_id,
               "stage": stage, "error": message}
        with open(self.root / "_errors.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
