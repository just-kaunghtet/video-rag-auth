"""`vidauth check-model`: verify that the caption model works on THIS machine / Ollama version."""
from __future__ import annotations

import time

import cv2
import numpy as np

from ..config import Config
from ..schemas import FrameCaption
from .caption import CAPTION_SCHEMA, PROMPT
from .ollama_client import OllamaClient, OllamaError


def _test_image() -> bytes:
    img = np.full((360, 640, 3), (60, 60, 60), np.uint8)
    cv2.rectangle(img, (40, 40), (600, 320), (200, 120, 40), -1)
    cv2.putText(img, "HELLO 42", (90, 210), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


def check_model(cfg: Config) -> dict:
    client = OllamaClient(cfg.runtime.ollama_url, cfg.captions.timeout_s)
    report: dict = {"ollama_version": client.health(), "model": cfg.captions.model}
    client.ensure_model(cfg.captions.model)
    options = {"temperature": cfg.captions.temperature, "num_ctx": cfg.captions.num_ctx,
               "num_predict": cfg.captions.num_predict}
    image = _test_image()
    endpoints = {}
    for endpoint in ("generate", "chat"):
        t0 = time.time()
        try:
            res = client.complete_json(endpoint, cfg.captions.model, PROMPT, [image], CAPTION_SCHEMA, options,
                                       cfg.captions.keep_alive, think=cfg.captions.think)
            caption = FrameCaption.model_validate(res.parsed) if res.parsed else None
            endpoints[endpoint] = {
                "seconds": round(time.time() - t0, 1),
                "schema_enforced": res.strict,           # raw reply was already valid JSON
                "parsed_ok": caption is not None,
                "read_text": bool(caption and any("42" in t or "HELLO" in t.upper() for t in caption.visible_text)),
                "sample": res.content[:160],
            }
        except OllamaError as e:
            endpoints[endpoint] = {"error": str(e)[:300]}
    report["endpoints"] = endpoints
    good = [e for e, r in endpoints.items() if r.get("schema_enforced") and r.get("parsed_ok")]
    report["recommendation"] = (
        f"captions.endpoint: {cfg.captions.endpoint} is fine" if cfg.captions.endpoint in good
        else (f"set captions.endpoint: {good[0]}" if good
              else "schema not enforced on either endpoint: update Ollama; lenient parsing will still be used"))
    client.unload(cfg.captions.model)
    return report