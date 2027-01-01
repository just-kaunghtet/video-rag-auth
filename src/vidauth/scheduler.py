"""Stage-major runner: finish one stage for ALL videos before starting the
next, so only one heavy model is resident at a time (6 GB VRAM friendly)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from .cache import Cache, source_fingerprint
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
    unknown = set(stages or ()) - set(STAGE_ORDER)
    if unknown:
        raise ValueError(f"Unknown pipeline stages: {', '.join(sorted(unknown))}")
    names = [s for s in STAGE_ORDER if s in (stages or STAGE_ORDER)]
    summary: dict[str, dict[str, int]] = {}
    source_hashes = {vid: source_fingerprint(path) for vid, path in videos.items()}

    for name in names:
        stage = STAGES[name]
        hashes = {vid: stage_hash(name, cfg, source_hashes[vid]) for vid in videos}
        blocked: set[str] = set()
        for vid in videos:
            stale = [dep for dep in stage.deps
                     if not cache.has(vid, dep, stage_hash(dep, cfg, source_hashes[vid]))]
            if stale:
                message = f"Missing or stale prerequisites for '{name}': {', '.join(stale)}"
                logger.error("[%s] %s: %s", name, vid, message)
                cache.log_error(vid, name, message)
                blocked.add(vid)
        todo = [v for v in videos if v not in blocked and (force or not cache.has(v, name, hashes[v]))]
        summary[name] = {"done": 0, "skipped": len(videos) - len(todo) - len(blocked),
                         "failed": len(blocked)}
        if not todo:
            logger.info("[%s] nothing to do (%d cached, %d blocked by prerequisites)",
                        name, summary[name]["skipped"], summary[name]["failed"])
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
                    cache.put(vid, name, result, hashes[vid])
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
