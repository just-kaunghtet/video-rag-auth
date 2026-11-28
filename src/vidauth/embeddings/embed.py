"""Embed segment texts and keyframe images and store them next to the records."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..schemas import EmbeddingsResult, VideoRecord
from .backends import ImageEmbedder, TextEmbedder


def embed_video(record: VideoRecord, text_model: TextEmbedder, image_model: ImageEmbedder,
                out_file: Path, text_model_name: str, image_model_name: str) -> EmbeddingsResult:
    texts = [s.text_for_retrieval for s in record.segments]
    valid = np.array([bool(t.strip()) for t in texts], dtype=bool)  # empty text -> masked out
    text_emb = text_model.encode([t if t.strip() else " " for t in texts]) if texts else np.zeros((0, 1))

    paths, seg_idx, times = [], [], []
    for s in record.segments:
        for kf in s.keyframes:
            paths.append(Path(kf.path))
            seg_idx.append(s.idx)
            times.append(kf.t)
    img_emb = image_model.encode(paths) if paths else np.zeros((0, 1))

    np.savez_compressed(
        out_file,
        text=text_emb.astype(np.float16), text_valid=valid,
        image=img_emb.astype(np.float16),
        image_segment_idx=np.array(seg_idx, dtype=np.int32), image_t=np.array(times, dtype=np.float32))
    return EmbeddingsResult(
        video_id=record.video_id, file=str(out_file), text_model=text_model_name,
        image_model=image_model_name, text_dim=int(text_emb.shape[-1]) if len(texts) else 0,
        image_dim=int(img_emb.shape[-1]) if paths else 0, n_segments=len(texts),
        n_keyframes=len(paths), segment_ids=[s.segment_id for s in record.segments])


def load_embeddings(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Arrays: text (n_seg, d), text_valid (n_seg,), image (n_kf, d), image_segment_idx, image_t."""
    with np.load(npz_path) as z:
        return {k: z[k] for k in z.files}