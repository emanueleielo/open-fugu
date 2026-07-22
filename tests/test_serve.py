"""Serve endpoint: OpenAI-compatible routing + completion shape, driven through the
pure `route()` function in mock mode. Zero network, zero sockets."""
from __future__ import annotations

import json

import pytest

import http.client
import threading

from open_fugu.serve.app import (
    MAX_BODY_BYTES,
    _coordinator_from_model,
    _extract_problem,
    chat_completion,
    create_server,
    list_models,
    route,
)


@pytest.fixture(autouse=True)
def _mock_mode(monkeypatch):
    # Every serve test runs offline: the coordinators use the mock seams.
    monkeypatch.setenv("FUGU_MOCK", "1")
    monkeypatch.setenv("FUGU_COORDINATOR", "trinity")
    monkeypatch.delenv("FUGU_SERVE_API_KEY", raising=False)


def test_health():
    assert route("GET", "/health", b"") == (200, {"status": "ok"})


def test_list_models_lists_coordinators():
    status, body = route("GET", "/v1/models", b"")
    assert status == 200
    ids = {m["id"] for m in body["data"]}
    assert {"fugu-trinity", "fugu-conductor"} <= ids


def test_model_field_maps_to_coordinator():
    assert _coordinator_from_model("fugu-conductor") == "conductor"
    assert _coordinator_from_model("fugu-trinity") == "trinity"
    assert _coordinator_from_model("fugu") == "trinity"        # bare -> default
    assert _coordinator_from_model("gpt-4o") == "trinity"      # unknown -> default
    assert _coordinator_from_model(None) == "trinity"


def test_chat_completion_shape_trinity():
    body = json.dumps({"messages": [{"role": "user", "content": "What is 2+2?"}]}).encode()
    status, resp = route("POST", "/v1/chat/completions", body)
    assert status == 200
    assert resp["object"] == "chat.completion"
    assert resp["choices"][0]["message"]["role"] == "assistant"
    assert "mock answer" in resp["choices"][0]["message"]["content"]
    assert set(resp["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens"}


def test_chat_completion_conductor_via_model_field():
    body = json.dumps(
        {"model": "fugu-conductor", "messages": [{"role": "user", "content": "Decompose this."}]}
    ).encode()
    status, resp = route("POST", "/v1/chat/completions", body)
    assert status == 200
    assert resp["choices"][0]["message"]["content"] == "[mock output from model 1]"
    assert resp["model"] == "fugu-conductor"


def test_bad_json_is_400():
    status, resp = route("POST", "/v1/chat/completions", b"{not json")
    assert status == 400 and "error" in resp


def test_missing_messages_is_400():
    status, resp = route("POST", "/v1/chat/completions", b"{}")
    assert status == 400 and "error" in resp


def test_unknown_route_is_404():
    status, resp = route("GET", "/nope", b"")
    assert status == 404 and resp["error"]["type"] == "not_found"


def test_chat_completion_pure_function():
    resp = chat_completion({"messages": [{"role": "user", "content": "hi"}]})
    assert resp["choices"][0]["finish_reason"] == "stop"
    # list_models is consistent with the pure function path
    assert list_models()["object"] == "list"


@pytest.fixture
def live_server():
    """A real server on an ephemeral loopback port (no external network)."""
    httpd = create_server("127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd.server_address[1]
    finally:
        httpd.shutdown()
        httpd.server_close()


def _post(port: int, body: bytes, headers: dict) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", "/v1/chat/completions", skip_accept_encoding=True)
        for k, v in headers.items():
            conn.putheader(k, v)
        conn.endheaders()
        if body:
            conn.send(body)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def test_live_server_round_trip(live_server):
    body = json.dumps({"messages": [{"role": "user", "content": "2+2?"}]}).encode()
    status, resp = _post(live_server, body, {"Content-Length": str(len(body))})
    assert status == 200 and resp["object"] == "chat.completion"


def test_negative_content_length_is_rejected_not_hung(live_server):
    # rfile.read(-1) would block until the client hangs up; must answer 400 instead.
    status, resp = _post(live_server, b"", {"Content-Length": "-1"})
    assert status == 400 and "error" in resp


def test_non_integer_content_length_is_400(live_server):
    status, _ = _post(live_server, b"", {"Content-Length": "abc"})
    assert status == 400


def test_oversized_body_is_413(live_server):
    status, resp = _post(live_server, b"", {"Content-Length": str(MAX_BODY_BYTES + 1)})
    assert status == 413 and "error" in resp


def test_content_part_arrays_are_flattened_to_text():
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "What is 2+2?"},
        {"type": "image_url", "image_url": {"url": "http://x"}},
    ]}]
    assert _extract_problem(msgs) == "What is 2+2?"
    assert _extract_problem([{"role": "user", "content": "plain"}]) == "plain"


@pytest.mark.parametrize("body", [
    {"messages": ["hi"]},                                # message not an object
    ["not", "an", "object"],                             # body not an object
    {"messages": [{"role": "user", "content": 42}]},     # bad content type
])
def test_malformed_requests_are_400_not_500(body):
    status, resp = route("POST", "/v1/chat/completions", json.dumps(body).encode())
    assert status == 400 and resp["error"]["type"] == "invalid_request_error"


def test_api_key_required_when_configured(monkeypatch):
    monkeypatch.setenv("FUGU_SERVE_API_KEY", "s3cret")
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
    assert route("POST", "/v1/chat/completions", body)[0] == 401
    assert route("POST", "/v1/chat/completions", body, "Bearer wrong")[0] == 401
    assert route("GET", "/v1/models", b"", "Basic s3cret")[0] == 401
    assert route("POST", "/v1/chat/completions", body, "Bearer s3cret")[0] == 200
    assert route("GET", "/v1/models", b"", "bearer s3cret")[0] == 200
    assert route("GET", "/health", b"")[0] == 200  # liveness stays open


def test_live_server_checks_authorization_header(live_server, monkeypatch):
    monkeypatch.setenv("FUGU_SERVE_API_KEY", "s3cret")
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
    hdrs = {"Content-Length": str(len(body))}
    assert _post(live_server, body, hdrs)[0] == 401
    assert _post(live_server, body, {**hdrs, "Authorization": "Bearer s3cret"})[0] == 200
