"""An OpenAI-compatible HTTP endpoint that answers via a Fugu coordinator.

One URL, one answer: a ``POST /v1/chat/completions`` request runs a coordinator
(TRINITY by default, or Conductor) over the hidden worker pool and returns a
single assistant message in the OpenAI chat-completions shape — so any OpenAI
client can point at it unchanged. Also serves ``GET /v1/models`` and ``GET
/health``.

Built on the **stdlib** ``http.server`` (no FastAPI/uvicorn dependency) so it runs
anywhere the core package installs and needs no extra. The request → answer
translation lives in pure, socket-free functions (:func:`chat_completion`,
:func:`list_models`, :func:`route`) that are unit-tested directly; the
``BaseHTTPRequestHandler`` is a thin I/O shell around :func:`route`.

The coordinator run goes through :func:`open_fugu.runtime.run_coordinator`, so the
same three modes apply: ``FUGU_MOCK=1`` (offline, zero keys), Conductor (API key
only), or TRINITY (``[train]`` extra + checkpoint). The worker pool is never
exposed over the wire — clients see only the final answer.
"""
from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import os
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from open_fugu.runtime import COORDINATORS, DEFAULT_COORDINATOR, run_coordinator
from open_fugu.workers.cost import CostLedger

# Model ids advertised over /v1/models and accepted in a request's "model" field.
# "fugu" (unqualified) maps to the default coordinator.
_MODEL_PREFIX = "fugu"
_MODEL_IDS = ["fugu", "fugu-trinity", "fugu-conductor"]


def _coordinator_from_model(model: str | None) -> str:
    """Map an OpenAI ``model`` field to a coordinator name (default if unknown).

    ``fugu-trinity`` → trinity, ``fugu-conductor`` → conductor, bare ``fugu`` or
    anything unrecognized → the default coordinator.
    """
    if not model:
        return DEFAULT_COORDINATOR
    name = model.strip().lower()
    if name.startswith(f"{_MODEL_PREFIX}-"):
        name = name[len(_MODEL_PREFIX) + 1:]
    return name if name in COORDINATORS else DEFAULT_COORDINATOR


def _content_text(content) -> str:
    """Text of an OpenAI message ``content``: a string, or a list of content parts.

    Clients that send the array form (``[{"type": "text", "text": ...}, ...]``)
    get their text parts joined; non-text parts (images, audio) are ignored.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"] if isinstance(part, dict) and isinstance(part.get("text"), str)
            else part if isinstance(part, str) else ""
            for part in content
        ).strip()
    raise ValueError("message 'content' must be a string or a list of content parts")


def _extract_problem(messages: list[dict]) -> str:
    """The problem text from OpenAI ``messages``: the last user turn, else all joined."""
    if not all(isinstance(m, dict) for m in messages):
        raise ValueError("each entry in 'messages' must be an object")
    user_turns = [_content_text(m.get("content")) for m in messages if m.get("role") == "user"]
    if user_turns:
        return user_turns[-1]
    return "\n".join(_content_text(m.get("content")) for m in messages).strip()


def list_models() -> dict:
    """The ``GET /v1/models`` body — advertises the coordinator-backed models."""
    created = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": mid, "object": "model", "created": created, "owned_by": "open-fugu"}
            for mid in _MODEL_IDS
        ],
    }


def chat_completion(payload: dict) -> dict:
    """Run the chosen coordinator on the request and return an OpenAI completion dict.

    Reads ``messages`` (required) and an optional ``model`` (selects the
    coordinator). Token usage is the REAL measured worker spend via a
    ``CostLedger`` (zero in mock mode, which bypasses the network).
    """
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty list")

    coordinator = _coordinator_from_model(payload.get("model"))
    problem = _extract_problem(messages)

    ledger = CostLedger()
    answer = run_coordinator(problem, coordinator=coordinator, ledger=ledger)

    tokens_in = sum(r.tokens_in for r in ledger.records)
    tokens_out = sum(r.tokens_out for r in ledger.records)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": payload.get("model") or f"{_MODEL_PREFIX}-{coordinator}",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": tokens_in,
            "completion_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        },
    }


def _error(status: int, message: str, etype: str = "invalid_request_error") -> tuple[int, dict]:
    return status, {"error": {"message": message, "type": etype}}


# Optional shared secret. When set, every /v1/* request must carry
# ``Authorization: Bearer <key>`` (what OpenAI clients send as their api_key).
API_KEY_ENV = "FUGU_SERVE_API_KEY"


def _authorized(authorization: str | None) -> bool:
    """True if no key is configured, or the bearer token matches it."""
    expected = os.getenv(API_KEY_ENV, "")
    if not expected:
        return True
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(token.strip().encode(), expected.encode())


def route(
    method: str, path: str, body: bytes, authorization: str | None = None
) -> tuple[int, dict]:
    """Pure request router: ``(method, path, body) -> (status, json_dict)``.

    Socket-free so the full routing + error handling is unit-testable without
    binding a port. The ``BaseHTTPRequestHandler`` below is a thin shell over this.
    ``authorization`` is the request's ``Authorization`` header, checked against
    ``FUGU_SERVE_API_KEY`` (if set) for everything except ``/health``.
    """
    path = path.split("?", 1)[0].rstrip("/") or "/"
    if method == "GET" and path == "/health":
        return 200, {"status": "ok"}
    if not _authorized(authorization):
        return _error(401, "invalid or missing API key", etype="authentication_error")
    if method == "GET" and path == "/v1/models":
        return 200, list_models()
    if method == "POST" and path == "/v1/chat/completions":
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError as exc:
            return _error(400, f"invalid JSON body: {exc}")
        try:
            return 200, chat_completion(payload)
        except ValueError as exc:
            return _error(400, str(exc))
        except Exception as exc:  # coordinator/runtime failure → 500, but never crash the server
            return _error(500, f"{type(exc).__name__}: {exc}", etype="server_error")
    return _error(404, f"no route for {method} {path}", etype="not_found")


# Upper bound on a request body. A chat request is a few KB; without a cap a
# client could make the server buffer an arbitrarily large body in memory.
MAX_BODY_BYTES = 1024 * 1024


def _content_length(raw: str | None) -> int | tuple[int, dict]:
    """Validate a ``Content-Length`` header: the length, or an error response.

    A missing header means an empty body. Negative or non-integer values are
    rejected (``rfile.read(-1)`` would block until the client closes the
    connection), as is anything above :data:`MAX_BODY_BYTES`.
    """
    if raw is None or raw.strip() == "":
        return 0
    try:
        length = int(raw)
    except ValueError:
        return _error(400, "invalid Content-Length header")
    if length < 0:
        return _error(400, "invalid Content-Length header")
    if length > MAX_BODY_BYTES:
        return _error(413, f"request body exceeds {MAX_BODY_BYTES} bytes")
    return length


class _FuguHandler(BaseHTTPRequestHandler):
    """Thin I/O shell: read the body, delegate to :func:`route`, write JSON."""

    server_version = "open-fugu/0.1"

    def _handle(self, method: str) -> None:
        length = _content_length(self.headers.get("Content-Length"))
        if isinstance(length, tuple):
            status, payload = length
            self.close_connection = True  # the unread body must not be parsed as a request
        else:
            body = self.rfile.read(length) if length else b""
            status, payload = route(
                method, self.path, body, self.headers.get("Authorization")
            )
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def log_message(self, *args) -> None:  # keep the server quiet by default
        pass


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Build (but do not start) the threaded HTTP server bound to ``host:port``."""
    return ThreadingHTTPServer((host, port), _FuguHandler)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    """``fugu serve`` entry: parse ``--host``/``--port`` and serve forever."""
    parser = argparse.ArgumentParser(prog="fugu serve", description="OpenAI-compatible Fugu endpoint")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if not os.getenv(API_KEY_ENV) and not _is_loopback(args.host):
        print(
            f"warning: serving on {args.host} without {API_KEY_ENV}; anyone who can "
            "reach this port can spend your provider credits. Set it to require "
            "'Authorization: Bearer <key>'.",
            file=sys.stderr,
            flush=True,
        )
    httpd = create_server(args.host, args.port)
    print(
        f"open-fugu serving on http://{args.host}:{args.port}  "
        f"(coordinator={DEFAULT_COORDINATOR}; POST /v1/chat/completions, GET /v1/models, /health)",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
