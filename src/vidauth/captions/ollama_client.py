"""Minimal Ollama HTTP client (stdlib only): health, model check, unload, JSON-schema chat."""
from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional


class OllamaError(RuntimeError):
    pass


class OllamaHTTPError(OllamaError):
    def __init__(self, status: int, body: str):
        super().__init__(f"Ollama HTTP {status}: {body[:300]}")
        self.status, self.body = status, body


@dataclass
class ChatResult:
    content: str
    parsed: Optional[dict]
    raw: dict


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", timeout_s: int = 180):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._think_supported = True  # flipped off if the server rejects `think`

    # ---- transport
    def _request(self, method: str, path: str, payload: Optional[dict] = None,
                 timeout: Optional[float] = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise OllamaHTTPError(e.code, e.read().decode("utf-8", errors="replace")) from e
        except urllib.error.URLError as e:
            raise OllamaError(f"Cannot reach Ollama at {self.base_url}: {e.reason}. "
                              "Start the Ollama app/service and check the URL.") from e

    # ---- admin
    def health(self) -> str:
        return str(self._request("GET", "/api/version", timeout=10).get("version", "?"))

    def list_models(self) -> list[str]:
        data = self._request("GET", "/api/tags", timeout=10)
        return [m.get("name", "") for m in data.get("models", [])]

    def ensure_model(self, model: str) -> None:
        names = self.list_models()
        if model not in names and f"{model}:latest" not in names:
            raise OllamaError(f"Model '{model}' is not installed. Run: ollama pull {model}\n"
                              f"Installed: {', '.join(names) or '(none)'}")

    def unload(self, model: str) -> None:
        try:
            self._request("POST", "/api/generate", {"model": model, "keep_alive": 0}, timeout=10)
        except OllamaError:
            pass

    # ---- chat
    def chat_json(self, model: str, prompt: str, images: list[bytes], schema: dict,
                  options: dict[str, Any], keep_alive: str = "10m") -> ChatResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt,
                          "images": [base64.b64encode(b).decode("ascii") for b in images]}],
            "stream": False,
            "format": schema,
            "options": options,
            "keep_alive": keep_alive,
        }
        if self._think_supported:
            payload["think"] = False  # no hidden reasoning tokens for captioning
        try:
            raw = self._request("POST", "/api/chat", payload)
        except OllamaHTTPError as e:
            if e.status == 400 and "think" in e.body.lower() and self._think_supported:
                self._think_supported = False  # model/server does not know `think`; retry without it
                payload.pop("think", None)
                raw = self._request("POST", "/api/chat", payload)
            else:
                raise
        msg = raw.get("message", {}) or {}
        content = (msg.get("content") or "").strip()
        if not content:
            hint = " (model produced only thinking tokens; use an -instruct tag or raise num_predict)" \
                if msg.get("thinking") else ""
            raise OllamaError("Empty response from model" + hint)
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            parsed = None
        return ChatResult(content=content, parsed=parsed if isinstance(parsed, dict) else None, raw=raw)