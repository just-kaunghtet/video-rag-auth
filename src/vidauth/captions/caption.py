"""Observation-only frame captioning with a local VLM through Ollama."""
from __future__ import annotations

import logging
from pathlib import Path

from pydantic import ValidationError

from ..config import CaptionsConfig
from ..schemas import CaptionItem, CaptionResult, FrameCaption, KeyframeResult
from .ollama_client import OllamaClient, OllamaError

logger = logging.getLogger("vidauth.captions")

PROMPT_VERSION = "v1"

PROMPT = """You are describing ONE video frame for a research pipeline that checks claims in short videos.
Report only what is directly visible in this frame.
Rules:
- Do not name real people or state who anyone is; describe them (e.g. "a man in a grey jacket").
- Do not state a specific place or event unless a visible sign or text says so.
- Do not judge whether the content is real, fake, edited or misleading.
- Copy any visible text exactly, in its original language, into visible_text.
- If you are not sure about something, put it in uncertain instead of the other fields.
Keep description to one or two factual sentences. Return JSON only."""

CAPTION_SCHEMA = FrameCaption.model_json_schema()


def caption_keyframes(client: OllamaClient, keyframes: KeyframeResult, video_id: str,
                      cfg: CaptionsConfig) -> CaptionResult:
    options = {"temperature": 0, "num_ctx": cfg.num_ctx, "num_predict": cfg.num_predict}
    items: list[CaptionItem] = []
    for kf in keyframes.keyframes:
        item = CaptionItem(segment_id=kf.segment_id, t=kf.t, path=kf.path)
        image = Path(kf.path).read_bytes()
        last_error = ""
        for attempt in range(cfg.max_retries + 1):
            try:
                res = client.chat_json(cfg.model, PROMPT, [image], CAPTION_SCHEMA, options, cfg.keep_alive)
                if res.parsed is None:
                    last_error = "model did not return valid JSON"
                    continue
                item.caption = FrameCaption.model_validate(res.parsed)
                last_error = ""
                break
            except ValidationError as e:
                last_error = f"schema validation failed: {e.errors()[0]['msg']}"
            except OllamaError as e:
                last_error = str(e)
                if "Cannot reach" in last_error:
                    raise  # server is down: abort the video instead of logging 100 failures
        if last_error:
            item.error = last_error
            logger.warning("caption failed for %s @%.1fs: %s", kf.segment_id, kf.t, last_error)
        items.append(item)
    return CaptionResult(video_id=video_id, model=cfg.model, prompt_version=PROMPT_VERSION, items=items)