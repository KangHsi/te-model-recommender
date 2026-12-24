"""A tiny local OpenAI-compatible mock server for offline tests.

Usage::

    with MockOpenAIServer(handler) as server:
        server.base_url       # http://127.0.0.1:<port>/v1
        server.requests       # list of parsed request bodies

``handler(request_body, index)`` returns either a ``dict`` (serialized as the
chat-completions response), a ``str`` (wrapped as a single assistant message),
or a ``(status, payload_dict_or_str)`` tuple for error responses.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple


class MockOpenAIServer:
    def __init__(self, handler: Optional[Callable[[Dict[str, Any], int], Any]] = None):
        self.handler = handler or (lambda body, index: {"choices": [{"message": {"content": "{}"}}]})
        self.requests: List[Dict[str, Any]] = []
        self.headers: List[Dict[str, str]] = []
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle ------------------------------------------------------
    def start(self) -> "MockOpenAIServer":
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # silence test output
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                except json.JSONDecodeError:
                    body = {"_raw": raw.decode("utf-8", errors="replace")}
                with outer._lock:
                    index = len(outer.requests)
                    outer.requests.append(body)
                    outer.headers.append({k: v for k, v in self.headers.items()})
                result = outer.handler(body, index)
                status = 200
                if isinstance(result, tuple):
                    status, result = result
                if isinstance(result, str):
                    payload = {"choices": [{"message": {"role": "assistant", "content": result}}]}
                else:
                    payload = result
                if isinstance(payload, bytes):
                    data = payload
                elif isinstance(payload, str):
                    data = payload.encode("utf-8")
                else:
                    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> "MockOpenAIServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- accessors ------------------------------------------------------
    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return "http://%s:%d/v1" % (host, port)


def chat_reply(content: str, model: str = "mock-model") -> Dict[str, Any]:
    """Build a chat-completions response payload."""
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }


def two_stage_handler(
    intent_obj: Dict[str, Any],
    ranking_obj: Dict[str, Any],
    stage1_prefix: str = "",
    stage2_prefix: str = "",
) -> Callable[[Dict[str, Any], int], Any]:
    """Handler that answers intent then ranking.

    The intent prompt is recognised by its system message so the handler keeps
    working when the same server is used for more than one CLI invocation.
    """

    intent_system_marker = "intent analyst"

    def handler(body: Dict[str, Any], index: int) -> Any:
        messages = body.get("messages") or []
        system = messages[0].get("content", "") if messages and isinstance(messages[0], dict) else ""
        if intent_system_marker in system or index == 0:
            return chat_reply(stage1_prefix + json.dumps(intent_obj, ensure_ascii=False))
        return chat_reply(stage2_prefix + json.dumps(ranking_obj, ensure_ascii=False))

    return handler
