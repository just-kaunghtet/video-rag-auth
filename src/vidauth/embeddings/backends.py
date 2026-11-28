"""Embedding backends. Real ones need `pip install -e ".[embeddings]"`
(sentence-transformers). Tests replace `make_backends` with fakes."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from ..config import EmbeddingsConfig
from ..utils import free_gpu


class TextEmbedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...
    def close(self) -> None: ...


class ImageEmbedder(Protocol):
    def encode(self, paths: list[Path]) -> np.ndarray: ...
    def close(self) -> None: ...


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class STTextEmbedder:
    """bge-m3 (multilingual) or any sentence-transformers text model."""

    def __init__(self, cfg: EmbeddingsConfig):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RuntimeError('sentence-transformers is not installed: pip install -e ".[embeddings]"') from e
        self.cfg = cfg
        device = _resolve_device(cfg.device)
        self.model = SentenceTransformer(cfg.text_model, device=device)
        self.model.max_seq_length = 512
        if device == "cuda":
            self.model.half()

    def encode(self, texts: list[str]) -> np.ndarray:
        texts = [t[: self.cfg.max_text_chars] for t in texts]
        return self.model.encode(texts, batch_size=self.cfg.batch_size, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=False)

    def close(self) -> None:
        self.model = None
        free_gpu()


class STImageEmbedder:
    """CLIP image encoder through sentence-transformers (e.g. clip-ViT-B-32)."""

    def __init__(self, cfg: EmbeddingsConfig):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RuntimeError('sentence-transformers is not installed: pip install -e ".[embeddings]"') from e
        self.cfg = cfg
        self.model = SentenceTransformer(cfg.image_model, device=_resolve_device(cfg.device))

    def encode(self, paths: list[Path]) -> np.ndarray:
        from PIL import Image
        images = []
        for p in paths:
            with Image.open(p) as im:
                images.append(im.convert("RGB").copy())
        return self.model.encode(images, batch_size=self.cfg.batch_size, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=False)

    def close(self) -> None:
        self.model = None
        free_gpu()


def make_backends(cfg: EmbeddingsConfig) -> tuple[TextEmbedder, ImageEmbedder]:
    return STTextEmbedder(cfg), STImageEmbedder(cfg)