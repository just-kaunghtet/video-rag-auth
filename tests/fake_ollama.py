"""A tiny fake Ollama server (stdlib) for tests."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class FakeOllama:
    def __init__(self, models=("qwen3-vl:4b-instruct-q4_K_M",), reject_think=False, bad_json_first=False):
        self.models = list(models)
        self.reject_think = reject_think
        self.bad_json_first = bad_json_first
        self.chat_requests: list[dict] = []
        self.unloaded: list[str] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence
                pass

            def _send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/version":
                    self._send(200, {"version": "0.13.0"})
                elif self.path == "/api/tags":
                    self._send(200, {"models": [{"name": m} for m in outer.models]})
                else:
                    self._send(404, {})

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/generate":
                    outer.unloaded.append(payload["model"])
                    self._send(200, {"done": True})
                elif self.path == "/api/chat":
                    if outer.reject_think and "think" in payload:
                        self._send(400, {"error": "model does not support think"})
                        return
                    outer.chat_requests.append(payload)
                    if outer.bad_json_first and len(outer.chat_requests) == 1:
                        content = "not json at all"
                    else:
                        content = json.dumps({"description": "A person speaks to the camera.",
                                              "people": ["one adult"], "objects": "microphone",
                                              "visible_text": ["HELLO"]})
                    self._send(200, {"message": {"role": "assistant", "content": content}})
                else:
                    self._send(404, {})

        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.server.shutdown()
        self.server.server_close()