"""Tests for the TRINITY cyclic loop (torch-free, fakes injected).

The coordinator module (trinity_head.TrinityCoordinator) needs torch + the 0.6B
model, so it is exercised in manual/integration runs, not in this fast unit suite.
"""
from __future__ import annotations

from open_fugu.scaffold import is_accept, run_trinity


def test_is_accept_robust():
    assert is_accept("ACCEPT the answer is 42")
    assert is_accept("accept: 42")
    assert is_accept("...so, ACCEPT.")
    assert not is_accept("UNACCEPTABLE")
    assert not is_accept("accepting the task")
    assert not is_accept("no")


def test_loop_stops_on_accept():
    script = [(3, "thinker"), (0, "worker"), (5, "verifier")]
    seen: list[tuple[int, str]] = []

    def decide(_condensed: str) -> tuple[int, str]:
        return script[min(len(seen), 2)]

    def worker(idx: int, role: str, prompt: str) -> str:
        seen.append((idx, role))
        if role == "verifier":
            return "ACCEPT: the answer is 42"
        if role == "worker":
            return "candidate: 42"
        return "thinking..."

    final = run_trinity("solve", decide, worker_fn=worker)
    assert final == "candidate: 42"
    assert [r for _, r in seen] == ["thinker", "worker", "verifier"]


def test_loop_terminates_without_accept():
    calls: list[str] = []

    def decide(_condensed: str) -> tuple[int, str]:
        return (0, "verifier") if len(calls) % 2 else (0, "worker")

    def worker(idx: int, role: str, prompt: str) -> str:
        calls.append(role)
        return "candidate X" if role == "worker" else "not yet"

    final = run_trinity("solve", decide, worker_fn=worker, max_turns=5)
    assert len(calls) == 5  # bounded by max_turns, no hang
    assert final == "candidate X"  # last worker answer
