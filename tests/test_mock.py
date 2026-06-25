"""Offline mock mode: the deterministic seams drive both real LangGraph graphs
to a terminating answer with zero network. This is what powers network-free CI."""
from __future__ import annotations

from open_fugu.mock import (
    is_mock,
    mock_decide_fn,
    run_conductor_offline,
    run_trinity_offline,
)


def test_is_mock_reads_env(monkeypatch):
    monkeypatch.delenv("FUGU_MOCK", raising=False)
    assert is_mock() is False
    for v in ("1", "true", "YES", "on"):
        monkeypatch.setenv("FUGU_MOCK", v)
        assert is_mock() is True
    monkeypatch.setenv("FUGU_MOCK", "0")
    assert is_mock() is False


def test_mock_decide_solves_then_verifies():
    # before any solver answer (O_0 == query) -> worker
    assert mock_decide_fn("just the query") == (0, "worker")
    # after a solver folded a reference_thought into O_k -> verifier
    assert mock_decide_fn("query\n<reference_thought_0>...</reference_thought_0>") == (0, "verifier")


def test_run_trinity_offline_terminates_with_answer():
    final, accepted = run_trinity_offline("What is 2+2?", return_accepted=True)
    assert accepted is True  # mock verifier ACCEPTs -> loop stops before max_turns
    assert "mock answer" in final


def test_run_conductor_offline_returns_final_step_output():
    final = run_conductor_offline("Decompose and answer this.")
    assert final == "[mock output from model 1]"  # last step's output
