"""Serve endpoint: OpenAI-compatible routing + completion shape, driven through the
pure `route()` function in mock mode. Zero network, zero sockets."""
from __future__ import annotations

import json

import pytest

from open_fugu.serve.app import _coordinator_from_model, chat_completion, list_models, route


@pytest.fixture(autouse=True)
def _mock_mode(monkeypatch):
    # Every serve test runs offline: the coordinators use the mock seams.
    monkeypatch.setenv("FUGU_MOCK", "1")
    monkeypatch.setenv("FUGU_COORDINATOR", "trinity")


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
