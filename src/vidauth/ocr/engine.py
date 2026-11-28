"""OCR engine adapter around RapidOCR (ONNX, CPU, Chinese + English models),
which leaves the whole GPU free for the VLM.

Two PyPI packages exist and both are supported:
  * `rapidocr`               (current package; engine(img) -> object with .boxes/.txts/.scores)
  * `rapidocr_onnxruntime`   (legacy package; engine(img) -> (result, elapsed))
`ocr.backend: auto` tries the current package first, then the legacy one.
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass

import numpy as np

from ..config import OcrConfig


@dataclass
class OcrBox:
    text: str
    score: float
    box: tuple[float, float, float, float]  # normalized x0, y0, x1, y1


_MODULES = {"rapidocr": "rapidocr", "onnxruntime": "rapidocr_onnxruntime"}
_ORDER = {"auto": ["rapidocr", "onnxruntime"], "rapidocr": ["rapidocr"], "onnxruntime": ["onnxruntime"]}


def _import_rapidocr(backend: str):
    """Return (RapidOCR class, kind). Raises RuntimeError with install help."""
    problems = []
    for kind in _ORDER[backend]:
        module = _MODULES[kind]
        try:
            return importlib.import_module(module).RapidOCR, kind
        except (ImportError, AttributeError) as e:
            # AttributeError: a folder named `rapidocr` (e.g. a git checkout) shadows the package
            problems.append(f"  - {module}: {type(e).__name__}: {e}")
    raise RuntimeError(
        "RapidOCR could not be imported.\n" + "\n".join(problems) + "\n"
        f"Python in use: {sys.executable}\n"
        "Install it into THIS environment with one of:\n"
        f"  {sys.executable} -m pip install rapidocr onnxruntime\n"
        f"  {sys.executable} -m pip install rapidocr-onnxruntime\n"
        "(a GitHub checkout of the repo is not importable unless installed from its `python/` "
        "subdirectory, and a local folder called `rapidocr` can shadow the real package)."
    )


class OcrEngine:
    def __init__(self, cfg: OcrConfig):
        self.cfg = cfg
        self._engine = None
        self._kind = ""

    @property
    def name(self) -> str:
        self.load()
        return f"rapidocr:{self._kind}"

    def load(self) -> None:
        if self._engine is not None:
            return
        cls, self._kind = _import_rapidocr(self.cfg.backend)
        self._engine = cls()

    def read(self, img_bgr: np.ndarray) -> list[OcrBox]:
        self.load()
        h, w = img_bgr.shape[:2]
        items: list[tuple] = []
        if self._kind == "onnxruntime":
            result, _ = self._engine(img_bgr)
            items = [(r[0], r[1], r[2]) for r in (result or [])]
        else:
            out = self._engine(img_bgr)
            if out is not None and out.boxes is not None and out.txts is not None:
                items = list(zip(out.boxes, out.txts, out.scores))

        boxes: list[OcrBox] = []
        for quad, text, score in items:
            text, score = str(text).strip(), float(score)
            if score < self.cfg.min_score or len(text) < self.cfg.min_chars:
                continue
            xs = [float(p[0]) for p in quad]
            ys = [float(p[1]) for p in quad]
            boxes.append(OcrBox(text=text, score=score, box=(
                max(0.0, min(xs) / w), max(0.0, min(ys) / h),
                min(1.0, max(xs) / w), min(1.0, max(ys) / h))))
        return boxes