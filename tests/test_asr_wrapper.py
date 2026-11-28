"""WhisperASR.transcribe with a fake model: checks array input, word conversion,
and that only GPU-type errors trigger the CPU retry. No weights are downloaded."""
import wave
from types import SimpleNamespace as NS

import numpy as np
import pytest

from vidauth.asr.transcribe import WhisperASR, is_gpu_error, load_wav_mono16k
from vidauth.config import AsrConfig


class FakeModel:
    def __init__(self, fail=False):
        self.fail = fail

    def transcribe(self, path, **kw):
        assert isinstance(path, np.ndarray) and path.dtype == np.float32  # bypasses PyAV decoding
        assert kw["word_timestamps"] and kw["vad_filter"]
        if self.fail:
            raise RuntimeError("CUDA error: no kernel image")
        seg = NS(start=0.0, end=2.0, text=" hi there", avg_logprob=-0.2, no_speech_prob=0.01,
                 words=[NS(word=" hi", start=0.0, end=0.5, probability=0.95),
                        NS(word=" there", start=0.6, end=1.2, probability=0.9)])
        return iter([seg]), NS(language="en", language_probability=0.99)


def _wav(tmp_path, rate=16000, channels=1, seconds=1.0):
    p = tmp_path / "a.wav"
    t = np.arange(int(rate * seconds * channels))
    pcm = (0.5 * 32767 * np.sin(2 * np.pi * 440 * t / rate)).astype("<i2")
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return p


def test_load_wav_returns_float32_in_range(tmp_path):
    a = load_wav_mono16k(_wav(tmp_path))
    assert a.dtype == np.float32 and len(a) == 16000 and abs(a).max() <= 1.0


def test_load_wav_rejects_wrong_format(tmp_path):
    with pytest.raises(ValueError):
        load_wav_mono16k(_wav(tmp_path, rate=44100))


def test_is_gpu_error_only_for_gpu_problems():
    assert is_gpu_error(RuntimeError("CUDA error: no kernel image"))
    assert is_gpu_error(RuntimeError("Library cublas64_12.dll is not found"))
    assert not is_gpu_error(TypeError("open() got an unexpected keyword argument 'metadata_errors'"))


def test_non_gpu_error_is_not_retried_on_cpu(tmp_path):
    class Boom(FakeModel):
        def transcribe(self, *a, **k):
            raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
    asr = WhisperASR(AsrConfig(device="cuda"))
    asr.model, asr.device = Boom(), "cuda"
    with pytest.raises(TypeError):
        asr.transcribe(_wav(tmp_path), "vid", 5.0)
    assert asr.device == "cuda"  # no pointless reload on CPU


def test_transcribe_converts_segments(tmp_path):
    asr = WhisperASR(AsrConfig())
    asr.model, asr.device = FakeModel(), "cpu"
    res = asr.transcribe(_wav(tmp_path), "vid", 5.0)
    assert res.language == "en" and res.text == "hi there"
    assert res.segments[0].words[1].w == " there" and not res.flags.no_speech


def test_gpu_failure_retries_on_cpu(monkeypatch, tmp_path):
    asr = WhisperASR(AsrConfig(device="cuda"))
    asr.model, asr.device = FakeModel(fail=True), "cuda"
    monkeypatch.setattr(asr, "_load", lambda dev, ct: (setattr(asr, "model", FakeModel()),
                                                       setattr(asr, "device", dev)))
    res = asr.transcribe(_wav(tmp_path), "vid", 5.0)
    assert asr.device == "cpu" and res.text == "hi there"