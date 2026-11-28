"""Convenience loaders for downstream stages (triggering, claims, retrieval)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from ..cache import Cache
from ..embeddings.embed import load_embeddings
from ..schemas import EmbeddingsResult, VideoRecord


def load_video_record(cache: Cache, video_id: str) -> VideoRecord:
    return cache.require(video_id, "records", VideoRecord)


def load_segment_embeddings(cache: Cache, video_id: str) -> Optional[dict[str, np.ndarray]]:
    res = cache.get(video_id, "embeddings", EmbeddingsResult)
    return None if res is None else load_embeddings(Path(res.file))