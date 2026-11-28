"""Stage-major runner: finish one stage for ALL videos before starting the
next, so only one heavy model is resident at a time (6 GB VRAM friendly)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from .cache import Cache
from .config import Config
from .stages import STAGE_ORDER, STAGES, stage_hash
from .utils import free_gpu, unload_ollama

logger = logging.getLogger("vidauth.scheduler")
# Stop a stage early when this many videos in a row fail with the same message
# (a systematic problem such as a library mismatch, not a bad video).
MAX_REPEAT_FAILURES = 3

def run_pipeline(videos: dict[str, Path], cfg: Config, stages: Optional[list[str]] = None,
                 force: bool = False) -> dict[str, dict[str, int]]:
    """Returns {stage: {"done": n, "skipped": n, "failed": n}}."""
    cache = Cache(cfg.paths.cache_root)
    names = [s for s in STAGE_ORDER if s in (stages or STAGE_ORDER)]
    summary: dict[str, dict[str, int]] = {}

    for name in names:
        stage = STAGES[name]
        h = stage_hash(name, cfg)
        todo = [v for v in videos if force or not cache.has(v, name, h)]
        summary[name] = {"done": 0, "skipped": len(videos) - len(todo), "failed": 0}
        if not todo:
            logger.info("[%s] nothing to do (%d cached)", name, len(videos))
            continue

        if stage.gpu and cfg.runtime.unload_ollama_before_gpu_stages:
            unload_ollama(cfg.runtime.ollama_url,
                          list(dict.fromkeys(cfg.runtime.ollama_models + [cfg.captions.model])))
            
        ctx = stage.setup(cfg)
        last_msg, repeats = None, 0
        try:
            for vid in tqdm(todo, desc=name, unit="video"):
                try:
                    result = stage.run(ctx, vid, videos[vid], cache, cfg)
                    cache.put(vid, name, result, h)
                    summary[name]["done"] += 1
                    last_msg, repeats = None, 0
                except Exception as e:  # keep going; one bad video must not stop the batch
                    msg = str(e)
                    logger.error("[%s] %s failed: %s", name, vid, msg)
                    cache.log_error(vid, name, msg)
                    summary[name]["failed"] += 1
                    repeats = repeats + 1 if msg == last_msg else 1
                    last_msg = msg
                    if repeats >= MAX_REPEAT_FAILURES:
                        logger.error("[%s] %d consecutive identical failures; aborting this stage. "
                                     "Fix the cause and re-run (finished videos are cached).",
                                     name, repeats)
                        break
        finally:
            stage.teardown(ctx)
            free_gpu()
    return summary
