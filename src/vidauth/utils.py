"""Small helpers: logging, GPU cleanup, Ollama unloading, video discovery."""
from __future__ import annotations

import gc
import json
import logging
import urllib.request
from pathlib import Path

logger = logging.getLogger("vidauth")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")


def free_gpu() -> None:
    """Release cached GPU memory between stages (torch is optional)."""
    gc.collect()
    try:
        import torch  # noqa: WPS433
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def unload_ollama(url: str, models: list[str]) -> None:
    """Ask a running Ollama server to evict models (keep_alive=0) so Whisper
    or OCR can use the VRAM. Silently does nothing if the server isn't running."""
    for model in models:
        try:
            req = urllib.request.Request(
                f"{url.rstrip('/')}/api/generate",
                data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=3).read()
            logger.info("Requested unload of Ollama model %s", model)
        except Exception:
            return  # server not running or model not loaded


def discover_videos(root: str | Path, exts: list[str]) -> dict[str, Path]:
    """Map video_id (file stem) -> path. Raises on duplicate stems."""
    root = Path(root)
    exts_l = {e.lower() for e in exts}
    out: dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts_l:
            if p.stem in out:
                raise ValueError(f"Duplicate video id '{p.stem}': {out[p.stem]} and {p}")
            out[p.stem] = p
    return out
