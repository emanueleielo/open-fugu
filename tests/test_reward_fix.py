"""Tests for `accuracy_of`'s reward modes.

The DEFAULT is now the paper-faithful **binary** R∈{0,1} (correct → 1.0, wrong →
0.0). The RETIRED **discretized** {1, 0.5, 0} mode (1.0 = correct+early-accept,
0.5 = correct but budget exhausted, 0.0 = wrong) is kept selectable via
``reward_mode="discretized"`` for A/B and is pinned here explicitly. All fakes —
zero API/model calls.
"""
from __future__ import annotations

import pytest
pytest.importorskip("torch")

import numpy as np

from open_fugu.data.schema import Problem, VerifyType
from open_fugu.training import accuracy_of


class _FakeCoord:
    """Duck-typed coordinator: params are inert; routing is driven by `decide_fn`."""

    def __init__(self, decide_fn):
        self._decide_fn = decide_fn
        self.p = np.zeros(5)

    def get_params(self) -> np.ndarray:
        return self.p.copy()

    def set_params(self, v) -> None:
        self.p = np.asarray(v)

    def decide(self, condensed: str) -> tuple[int, str]:
        return self._decide_fn(condensed)


def _math_problem(answer: str = "4") -> Problem:
    return Problem(
        id="t1",
        source="test",
        domain="math",
        question="2+2",
        verify_type=VerifyType.MATH,
        answer=answer,
        choices=None,
    )


def test_correct_and_accepted():
    """worker (correct) at turn 0, verifier ACCEPT at turn 1 -> reward 1.0."""

    def decide(condensed: str) -> tuple[int, str]:
        # Once a solver has answered (its reference_thought is in O_k), verify.
        return (5, "verifier") if "reference_thought" in condensed else (0, "worker")

    def worker(idx: int, role: str, prompt: str) -> str:
        return "ACCEPT 4" if role == "verifier" else "\\boxed{4}"

    co = _FakeCoord(decide)
    assert accuracy_of(co, co.get_params(), [_math_problem("4")], worker_fn=worker) == 1.0


def test_correct_no_accept():
    """5 worker turns, correct answer, never any ACCEPT -> reward 0.5.

    This pins the now-RETIRED ``discretized`` mode (binary is the default), so it
    opts in explicitly; under binary the same rollout would score 1.0 (see
    `test_binary_mode_correct_no_accept_scores_one`).
    """

    def decide(_condensed: str) -> tuple[int, str]:
        return (0, "worker")  # always worker, so no verifier ever ACCEPTs

    def worker(idx: int, role: str, prompt: str) -> str:
        return "\\boxed{4}"

    co = _FakeCoord(decide)
    assert accuracy_of(
        co, co.get_params(), [_math_problem("4")], worker_fn=worker, max_turns=5,
        reward_mode="discretized",
    ) == 0.5


def test_wrong():
    """Wrong answer (even with an ACCEPT path) -> reward 0.0."""

    def decide(condensed: str) -> tuple[int, str]:
        return (5, "verifier") if "worker" in condensed else (0, "worker")

    def worker(idx: int, role: str, prompt: str) -> str:
        return "ACCEPT 5" if role == "verifier" else "\\boxed{5}"  # gold is 4

    co = _FakeCoord(decide)
    assert accuracy_of(co, co.get_params(), [_math_problem("4")], worker_fn=worker) == 0.0


def test_binary_mode_correct_no_accept_scores_one():
    """Paper-faithful binary reward: correct scores 1.0 even WITHOUT early-accept.

    The discretized mode would give this 0.5 (correct, budget exhausted); binary
    R∈{0,1} gives 1.0 — that difference is the whole point of the A/B.
    """

    def decide(_condensed: str) -> tuple[int, str]:
        return (0, "worker")  # always worker -> no ACCEPT ever fires

    def worker(idx: int, role: str, prompt: str) -> str:
        return "\\boxed{4}"

    co = _FakeCoord(decide)
    assert accuracy_of(
        co, co.get_params(), [_math_problem("4")],
        worker_fn=worker, max_turns=5, reward_mode="binary",
    ) == 1.0


def test_binary_mode_wrong_scores_zero():
    """Binary reward: a wrong answer scores 0.0."""

    def decide(_condensed: str) -> tuple[int, str]:
        return (0, "worker")

    def worker(idx: int, role: str, prompt: str) -> str:
        return "\\boxed{5}"  # gold is 4

    co = _FakeCoord(decide)
    assert accuracy_of(
        co, co.get_params(), [_math_problem("4")],
        worker_fn=worker, reward_mode="binary",
    ) == 0.0
