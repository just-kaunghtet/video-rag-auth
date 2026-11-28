import pytest

from fake_ollama import FakeOllama
from vidauth.captions.caption import PROMPT, caption_keyframes
from vidauth.captions.ollama_client import OllamaClient, OllamaError
from vidauth.config import CaptionsConfig
from vidauth.schemas import FrameCaption, Keyframe, KeyframeResult


def _kfs(tmp_path, n=2):
    kfs = []
    for i in range(n):
        p = tmp_path / f"f{i}.jpg"
        p.write_bytes(b"\xff\xd8fakejpeg")
        kfs.append(Keyframe(segment_id="v_s000", k=i, t=float(i), path=str(p)))
    return KeyframeResult(video_id="v", keyframes=kfs)


def test_client_health_models_and_unload():
    with FakeOllama() as srv:
        c = OllamaClient(srv.url)
        assert c.health() == "0.13.0"
        c.ensure_model("qwen3-vl:4b-instruct-q4_K_M")
        with pytest.raises(OllamaError, match="ollama pull"):
            c.ensure_model("missing:model")
        c.unload("qwen3-vl:4b-instruct-q4_K_M")
        assert srv.unloaded == ["qwen3-vl:4b-instruct-q4_K_M"]


def test_unreachable_server_has_actionable_error():
    with pytest.raises(OllamaError, match="Cannot reach Ollama"):
        OllamaClient("http://127.0.0.1:9", timeout_s=2).health()


def test_caption_keyframes_sends_image_schema_and_coerces_types(tmp_path):
    with FakeOllama() as srv:
        res = caption_keyframes(OllamaClient(srv.url), _kfs(tmp_path), "v", CaptionsConfig())
    assert len(res.items) == 2 and all(i.error is None for i in res.items)
    cap = res.items[0].caption
    assert cap.people == "one adult" and cap.objects == ["microphone"]  # list->str, str->list coercion
    req = srv.chat_requests[0]
    assert req["format"]["type"] == "object" and "description" in req["format"]["properties"]
    assert len(req["messages"][0]["images"]) == 1 and req["messages"][0]["content"] == PROMPT
    assert req["options"]["temperature"] == 0 and req["think"] is False


def test_think_rejected_retries_without_it(tmp_path):
    with FakeOllama(reject_think=True) as srv:
        client = OllamaClient(srv.url)
        res = caption_keyframes(client, _kfs(tmp_path, 2), "v", CaptionsConfig())
    assert all(i.error is None for i in res.items)
    assert all("think" not in r for r in srv.chat_requests) and client._think_supported is False


def test_invalid_json_is_retried_then_recorded(tmp_path):
    with FakeOllama(bad_json_first=True) as srv:
        res = caption_keyframes(OllamaClient(srv.url), _kfs(tmp_path, 1), "v", CaptionsConfig(max_retries=1))
    assert res.items[0].error is None and len(srv.chat_requests) == 2   # second attempt succeeded
    with FakeOllama(bad_json_first=True) as srv:
        res = caption_keyframes(OllamaClient(srv.url), _kfs(tmp_path, 1), "v", CaptionsConfig(max_retries=0))
    assert res.items[0].caption is None and "valid JSON" in res.items[0].error


def test_frame_caption_validator_handles_none_and_junk():
    c = FrameCaption.model_validate({"description": None, "objects": None, "visible_text": "x", "people": ["a", "b"]})
    assert c.description == "" and c.objects == [] and c.visible_text == ["x"] and c.people == "a, b"