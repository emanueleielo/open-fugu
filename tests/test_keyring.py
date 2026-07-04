"""Tests for OpenRouter multi-key failover (workers/keyring.py + cost.call_worker).

Covers the ring's rotation/idempotency, the narrow 402-vs-429 detector, the
config parsing of an ordered key list, and the end-to-end failover in
`call_worker` (a depleted account rolls onto the next and the call succeeds).
"""
from types import SimpleNamespace

import pytest

from open_fugu.config import _openrouter_keys
from open_fugu.pool import POOL
from open_fugu.workers import cost
from open_fugu.workers.keyring import KeyRing, looks_like_credit_exhaustion


# --------------------------------------------------------------------------- #
# KeyRing rotation
# --------------------------------------------------------------------------- #

def test_keyring_empty():
    ring = KeyRing([])
    assert len(ring) == 0
    assert ring.current() is None
    assert ring.advance("anything") is None


def test_keyring_dedup_and_blanks_preserve_order():
    ring = KeyRing(["a", "", "b", "a", "c"])  # blank + duplicate "a" dropped
    assert len(ring) == 3
    assert ring.current() == "a"


def test_keyring_single_key_has_nowhere_to_advance():
    ring = KeyRing(["only"])
    # advance returns the SAME key when there is no successor (caller's "no more keys" signal)
    assert ring.advance("only") == "only"
    assert ring.current() == "only"


def test_keyring_advances_then_stops_at_last():
    ring = KeyRing(["k1", "k2", "k3"])
    assert ring.current() == "k1"
    assert ring.advance("k1") == "k2"
    assert ring.advance("k2") == "k3"
    # on the last key: advance is a no-op that returns the same key
    assert ring.advance("k3") == "k3"
    assert ring.current() == "k3"


def test_keyring_advance_is_idempotent_under_stale_key():
    """N threads all failing on the SAME key must advance EXACTLY once."""
    ring = KeyRing(["k1", "k2", "k3"])
    assert ring.advance("k1") == "k2"   # first failure rotates
    # a second (stale) failure still referencing k1 must NOT skip k2 -> k3
    assert ring.advance("k1") == "k2"
    assert ring.current() == "k2"


# --------------------------------------------------------------------------- #
# Credit-exhaustion detection (must fire on 402, must NOT fire on 429)
# --------------------------------------------------------------------------- #

class _Err(Exception):
    def __init__(self, msg="", status_code=None):
        super().__init__(msg)
        if status_code is not None:
            self.status_code = status_code


def test_detect_402_status_code():
    assert looks_like_credit_exhaustion(_Err("boom", status_code=402))


def test_detect_402_on_nested_response():
    exc = Exception("err")
    exc.response = SimpleNamespace(status_code=402)
    assert looks_like_credit_exhaustion(exc)


def test_detect_insufficient_credits_message():
    assert looks_like_credit_exhaustion(Exception("Error: Insufficient credits, add more"))
    assert looks_like_credit_exhaustion(Exception("This request requires more credits"))


def test_429_rate_limit_is_not_credit_exhaustion():
    assert not looks_like_credit_exhaustion(_Err("rate limited", status_code=429))
    assert not looks_like_credit_exhaustion(Exception("429 Too Many Requests"))


def test_429_mentioning_quota_is_not_credit_exhaustion():
    # Providers often word rate limits as "quota"; a clean 429 must never rotate keys.
    assert not looks_like_credit_exhaustion(_Err("Rate limit quota exceeded", status_code=429))
    exc = Exception("quota exceeded for this minute")
    exc.response = SimpleNamespace(status_code=429)
    assert not looks_like_credit_exhaustion(exc)


def test_generic_error_is_not_credit_exhaustion():
    assert not looks_like_credit_exhaustion(Exception("connection reset"))


# --------------------------------------------------------------------------- #
# config: ordered key list parsing
# --------------------------------------------------------------------------- #

def test_config_parses_numbered_and_comma_keys(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary, dup")
    monkeypatch.setenv("OPENROUTER_API_KEY_2", "secondary")
    monkeypatch.setenv("OPENROUTER_API_KEY_3", "dup")  # duplicate -> dropped
    monkeypatch.delenv("OPENROUTER_API_KEY_4", raising=False)
    assert _openrouter_keys() == ["primary", "dup", "secondary"]


def test_config_empty_when_unset(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY_2", raising=False)
    assert _openrouter_keys() == []


# --------------------------------------------------------------------------- #
# End-to-end failover through call_worker
# --------------------------------------------------------------------------- #

class _Credit402(Exception):
    status_code = 402


class _FakeModel:
    """Stands in for a built chat model: fails (402) iff its baked key is dead."""

    def __init__(self, key, dead_keys):
        self.key = key
        self.dead_keys = dead_keys

    def invoke(self, _messages):
        if self.key in self.dead_keys:
            raise _Credit402("Insufficient credits")
        return SimpleNamespace(content="ANSWER")


@pytest.fixture
def or_failover(monkeypatch):
    """Wire call_worker onto a 2-key ring with a controllable set of dead keys."""
    ring = KeyRing(["k1", "k2"])
    dead: set[str] = set()
    monkeypatch.setattr(cost, "OR_KEYS", ring)
    monkeypatch.setattr(cost, "route_backend", lambda spec: "openrouter")
    monkeypatch.setattr(cost, "build_chat_model",
                        lambda spec, **kw: _FakeModel(ring.current(), dead))
    return ring, dead


def test_call_worker_rotates_past_exhausted_key(or_failover):
    ring, dead = or_failover
    dead.add("k1")  # primary account is out of credits
    rec = cost.call_worker(POOL[0].id, "hello")
    assert rec.text == "ANSWER"        # succeeded after rolling to k2
    assert ring.current() == "k2"      # ring advanced exactly one account


def test_call_worker_raises_when_all_keys_exhausted(or_failover):
    ring, dead = or_failover
    dead.update({"k1", "k2"})          # both accounts dead
    with pytest.raises(_Credit402):
        cost.call_worker(POOL[0].id, "hello")
    assert ring.current() == "k2"      # rotated to the last, then surfaced the error
