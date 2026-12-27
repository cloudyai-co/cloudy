"""
tests/fake_gateway.py
─────────────────────────────────────────────────────────────────────────────
A tiny in-process OpenAI-compatible HTTP gateway for tests.

Runs a ThreadingHTTPServer bound to 127.0.0.1 on an ephemeral port and
records every request (method, path, headers, JSON body) so tests can assert
exactly what the router sent over the wire.  No external network access.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):   # keep test output clean
        pass


def default_models_payload():
    return {
        "data": [
            {
                "id": "acme/strong",
                "pricing": {
                    "prompt": "0.000003",
                    "completion": "0.000015",
                    "input_cache_read": "0.0000003",
                },
                "context_length": 200_000,
                "architecture": {"output_modalities": ["text"]},
            },
            {
                "id": "acme/cheap",
                "pricing": {
                    "prompt": "0.0000005",
                    "completion": "0.0000015",
                    "input_cache_read": "0.00000005",
                },
                "context_length": 128_000,
                "architecture": {"output_modalities": ["text"]},
            },
        ]
    }


class FakeGateway:
    """Tiny OpenAI-compatible gateway running on 127.0.0.1 in a background thread."""

    def __init__(self) -> None:
        self.requests = []
        self.fail_next = 0
        self.error_status = 500
        self.error_body = {"error": {"message": "temporary failure"}}
        self.models_status = 200
        self.models_payload = default_models_payload()
        self.stream_chunks = [
            {"id": "c1", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}]},
            {"id": "c1", "choices": [{"index": 0, "delta": {"content": "lo"}}]},
            {"id": "c1", "choices": [], "usage": {
                "prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9,
            }},
        ]
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _send_json(self, status, payload):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                gateway.requests.append({
                    "method": "GET",
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": None,
                })
                if not self.path.endswith("/models"):
                    self._send_json(404, {"error": {"message": "not found"}})
                    return
                if gateway.models_status != 200:
                    self._send_json(gateway.models_status, {"error": {"message": "models unavailable"}})
                    return
                self._send_json(200, gateway.models_payload)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw) if raw else {}
                gateway.requests.append({
                    "method": "POST",
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                })
                if gateway.fail_next > 0:
                    gateway.fail_next -= 1
                    self._send_json(gateway.error_status, gateway.error_body)
                    return
                if body.get("model") == "fail":
                    self._send_json(404, {"error": {"message": "model not found", "type": "invalid_request_error"}})
                    return
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for chunk in gateway.stream_chunks:
                        data = ("data: " + json.dumps(chunk) + "\n\n").encode("utf-8")
                        self.wfile.write(("%X\r\n" % len(data)).encode("ascii") + data + b"\r\n")
                        self.wfile.flush()
                    done = b"data: [DONE]\n\n"
                    self.wfile.write(("%X\r\n" % len(done)).encode("ascii") + done + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return
                self._send_json(200, {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": body.get("model"),
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": f"echo from {body.get('model')}"},
                        "finish_reason": "stop",
                    }],
                    "usage": {
                        "prompt_tokens": 9,
                        "completion_tokens": 4,
                        "total_tokens": 13,
                        "prompt_tokens_details": {"cached_tokens": 2},
                    },
                })

        self.server = _QuietServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self.thread.start()

    def posts(self):
        return [r for r in self.requests if r["method"] == "POST"]

    def gets(self):
        return [r for r in self.requests if r["method"] == "GET"]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
