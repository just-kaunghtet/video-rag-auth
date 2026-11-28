"""Speech recognition with faster-whisper (word timestamps, VAD, CPU fallback)."""
from __future__ import annotations

import logging
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
from pathlib import Path
from typing import Any, Optional

from ..config import AsrConfig
from ..schemas import AsrFlags, AsrResult, AsrSegment, Word
from ..utils import free_gpu

logger = logging.getLogger("vidauth.asr")


def build_result(video_id: str, model_name: str, language: Optional[str],
                 language_probability: Optional[float], duration_s: float,
                 raw_segments: list[dict[str, Any]], cfg: AsrConfig) -> AsrResult:
    """Pure function (no model needed): filter hallucinations, compute flags."""
    segments: list[AsrSegment] = []
    for raw in raw_segments:
        nsp, alp = raw.get("no_speech_prob"), raw.get("avg_logprob")
        # Whisper hallucinates text over music/silence: low-confidence + likely-silence.
        if (nsp is not None and alp is not None
                and nsp > cfg.no_speech_threshold and alp < cfg.logprob_threshold):
            continue
        text = (raw.get("text") or "").strip()
        if not text:
            continue
        words = [Word(w=w["w"], t0=w["t0"], t1=w["t1"], p=w["p"]) for w in raw.get("words") or []]
        segments.append(AsrSegment(idx=len(segments), start=raw["start"], end=raw["end"], text=text,
                                   avg_logprob=alp, no_speech_prob=nsp, words=words))

    all_words = [w for s in segments for w in s.words]
    if all_words:
        speech = sum(max(0.0, w.t1 - w.t0) for w in all_words)
        mean_conf: Optional[float] = sum(w.p for w in all_words) / len(all_words)
    else:
        speech = sum(max(0.0, s.end - s.start) for s in segments)
        mean_conf = None

    flags = AsrFlags(
        no_speech=speech < cfg.min_speech_s,
        low_conf=mean_conf is not None and mean_conf < cfg.low_conf_threshold,
    )
    return AsrResult(video_id=video_id, model=model_name, language=language,
                     language_probability=language_probability, duration_s=duration_s,
                     speech_duration_s=round(speech, 3),
                     mean_word_conf=None if mean_conf is None else round(mean_conf, 4),
                     flags=flags, segments=segments)


def empty_result(video_id: str, model_name: str, duration_s: float, no_audio: bool) -> AsrResult:
    return AsrResult(video_id=video_id, model=model_name, duration_s=duration_s,
                     flags=AsrFlags(no_audio=no_audio, no_speech=True))


def speech_boundaries(result: AsrResult, min_pause_s: float = 0.5) -> list[float]:
    """Candidate segment boundaries for Step 2: sentence/segment ends plus the
    midpoint of every pause of at least `min_pause_s` between consecutive words."""
    points: set[float] = {round(s.end, 3) for s in result.segments}
    words = [w for s in result.segments for w in s.words]
    for a, b in zip(words, words[1:]):
        if b.t0 - a.t1 >= min_pause_s:
            points.add(round((a.t1 + b.t0) / 2, 3))
    return sorted(points)
def load_wav_mono16k(path: str | Path) -> np.ndarray:
    """Read the 16 kHz mono PCM wav written by `extract_audio` as float32 in [-1, 1].

    Passing an array to faster-whisper bypasses its PyAV-based decoder, which breaks
    on some PyAV/faster-whisper version combinations (e.g. "open() got an unexpected
    keyword argument 'metadata_errors'")."""
    with wave.open(str(path), "rb") as wf:
        channels, width, rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        if (channels, width, rate) != (1, 2, 16000):
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit wav, got "
                             f"{rate} Hz, {channels} ch, {8 * width}-bit")
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


_GPU_ERROR_HINTS = ("cuda", "cublas", "cudnn", "out of memory", "no kernel image", "cudart",
                    "device-side", "nvrtc", "driver")


def is_gpu_error(exc: BaseException) -> bool:
    """True only for errors that retrying on the CPU can plausibly fix."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(h in msg for h in _GPU_ERROR_HINTS)

class WhisperASR:
    """Lazy-loading wrapper. Call close() when the stage is done to free VRAM."""

    def __init__(self, cfg: AsrConfig):
        self.cfg = cfg
        self.model = None
        self.device = cfg.device
        self.compute_type = cfg.compute_type

    @property
    def name(self) -> str:
        return f"faster-whisper:{self.cfg.model_size}"

    def _load(self, device: str, compute_type: str) -> None:
        from faster_whisper import WhisperModel
        self.model = WhisperModel(self.cfg.model_size, device=device, compute_type=compute_type,
                                  download_root=self.cfg.model_dir)
        self.device, self.compute_type = device, compute_type
        logger.info("Loaded %s on %s (%s)", self.name, device, compute_type)

    def load(self) -> None:
        if self.model is not None:
            return
        try:
            self._load(self.cfg.device, self.cfg.compute_type)
        except Exception as e:  # missing CUDA/cuDNN libs, not enough VRAM, ...
            logger.warning("Whisper failed on %s (%s); falling back to CPU int8", self.cfg.device, e)
            self._load("cpu", "int8")

    def _run(self, wav: Path) -> tuple[list[dict], Any]:
        audio = load_wav_mono16k(wav)
        segments_iter, info = self.model.transcribe(
            audio,
            beam_size=self.cfg.beam_size,
            word_timestamps=True,
            vad_filter=self.cfg.vad_filter,
            vad_parameters={"min_silence_duration_ms": self.cfg.vad_min_silence_ms},
            language=self.cfg.language,
            condition_on_previous_text=False,  # reduces repetition loops
        )
        raw: list[dict] = []
        for seg in segments_iter:  # generator: decoding happens here
            raw.append({
                "start": float(seg.start), "end": float(seg.end), "text": seg.text,
                "avg_logprob": getattr(seg, "avg_logprob", None),
                "no_speech_prob": getattr(seg, "no_speech_prob", None),
                "words": [{"w": w.word, "t0": float(w.start), "t1": float(w.end),
                           "p": float(w.probability)} for w in (seg.words or [])],
            })
        return raw, info

    def transcribe(self, wav: str | Path, video_id: str, duration_s: float) -> AsrResult:
        self.load()
        wav = Path(wav)
        try:
            raw, info = self._run(wav)
        except Exception as e:
            # Retry on CPU only for GPU-type errors; anything else (bad audio, library
            # mismatch, ...) would fail identically on CPU, so surface it immediately.
            if self.device == "cpu" or not is_gpu_error(e):
                raise
            # CUDA errors often only surface at the first decode call
            logger.warning("GPU transcription failed (%s); retrying on CPU int8", e)
            self.close()
            self._load("cpu", "int8")
            raw, info = self._run(wav)
        return build_result(video_id, self.name, getattr(info, "language", None),
                            getattr(info, "language_probability", None), duration_s, raw, self.cfg)

    def close(self) -> None:
        self.model = None
        free_gpu()
