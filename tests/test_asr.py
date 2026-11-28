from vidauth.asr.transcribe import build_result, speech_boundaries
from vidauth.config import AsrConfig

CFG = AsrConfig()


def seg(start, end, text, words=None, nsp=0.01, alp=-0.2):
    return {"start": start, "end": end, "text": text, "no_speech_prob": nsp, "avg_logprob": alp,
            "words": words or []}


def w(word, t0, t1, p=0.9):
    return {"w": word, "t0": t0, "t1": t1, "p": p}


def test_hallucinated_segment_is_dropped_and_flags_set():
    raw = [seg(0, 2, "thanks for watching", nsp=0.9, alp=-1.5)]
    res = build_result("v", "m", "en", 0.9, 10.0, raw, CFG)
    assert res.segments == [] and res.flags.no_speech


def test_flags_and_text_in_window():
    raw = [seg(0.0, 3.0, "hello big world", [w(" hello", 0.0, 0.5), w(" big", 0.6, 1.0), w(" world", 2.0, 2.5)]),
           seg(4.0, 6.0, "second part", [w(" second", 4.0, 4.6), w(" part", 4.7, 5.2)])]
    res = build_result("v", "m", "en", 0.99, 10.0, raw, CFG)
    assert not res.flags.no_speech and not res.flags.low_conf
    assert res.text_in(0.0, 3.0) == "hello big world"
    assert res.text_in(4.0, 6.0) == "second part"
    assert res.text_in(3.0, 4.0) == ""


def test_low_confidence_flag():
    raw = [seg(0, 3, "mumble mumble mumble", [w(" mumble", 0, 1, 0.3), w(" mumble", 1, 2, 0.4), w(" mumble", 2, 3, 0.2)])]
    assert build_result("v", "m", "en", 0.5, 5.0, raw, CFG).flags.low_conf


def test_speech_boundaries_include_segment_ends_and_pauses():
    raw = [seg(0.0, 3.0, "a b c", [w(" a", 0.0, 0.5), w(" b", 0.6, 1.0), w(" c", 2.0, 2.5)])]
    res = build_result("v", "m", "en", 0.9, 5.0, raw, CFG)
    pts = speech_boundaries(res, min_pause_s=0.5)
    assert 3.0 in pts and 1.5 in pts  # segment end + midpoint of the 1.0 s pause
