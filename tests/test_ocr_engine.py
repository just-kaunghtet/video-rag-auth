import importlib

import cv2
import numpy as np
import pytest

from vidauth.config import OcrConfig
from vidauth.ocr.engine import OcrEngine


def _img():
    img = np.full((360, 640, 3), (200, 60, 20), np.uint8)
    cv2.putText(img, "HELLO WORLD", (40, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8, cv2.LINE_AA)
    cv2.putText(img, "HELLO WORLD", (40, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
    return img


@pytest.mark.parametrize("backend,module", [("rapidocr", "rapidocr"), ("onnxruntime", "rapidocr_onnxruntime")])
def test_backend_reads_text(backend, module):
    pytest.importorskip(module)
    eng = OcrEngine(OcrConfig(backend=backend))
    boxes = eng.read(_img())
    assert any("HELLO" in b.text.upper() for b in boxes)
    assert all(0 <= v <= 1 for b in boxes for v in b.box)


def test_missing_package_gives_actionable_error(monkeypatch):
    def boom(name, *a, **k):
        raise ModuleNotFoundError(f"No module named '{name}'")
    monkeypatch.setattr(importlib, "import_module", boom)
    with pytest.raises(RuntimeError) as e:
        OcrEngine(OcrConfig(backend="auto")).load()
    msg = str(e.value)
    assert "pip install rapidocr" in msg and "Python in use" in msg