"""Worker client: backend selection must never leak a non-OpenRouter key."""
from __future__ import annotations

import pytest

from open_fugu.pool import POOL
from open_fugu.workers import client
from open_fugu.workers.keyring import KeyRing


@pytest.fixture
def no_openrouter_key(monkeypatch):
    monkeypatch.setattr(client, "OR_KEYS", KeyRing([]))
    settings = client.get_settings().model_copy(
        update={"openrouter_api_key": None, "openrouter_api_keys": []}
    )
    monkeypatch.setattr(client, "get_settings", lambda: settings)


def test_missing_openrouter_key_raises_instead_of_using_openai_key(
    no_openrouter_key, monkeypatch
):
    # ChatOpenAI falls back to OPENAI_API_KEY when api_key is None; that key must
    # never be sent to openrouter.ai.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-leak")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        client.build_chat_model(POOL[0])


def test_openrouter_model_uses_active_ring_key(monkeypatch):
    monkeypatch.setattr(client, "OR_KEYS", KeyRing(["or-key-1"]))
    model = client.build_chat_model(POOL[0])
    assert model.openai_api_key.get_secret_value() == "or-key-1"
    assert model.openai_api_base == "https://openrouter.ai/api/v1"
