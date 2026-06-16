"""Tests for TRINITY training: sep-CMA-ES engine + fitness wiring (torch-free).

The real coordinator (torch + 0.6B model) is exercised in the mini-run, not here;
these use duck-typed fakes so the suite stays fast and dependency-light.
"""
from __future__ import annotations

import numpy as np

from open_fugu.data.schema import Problem, VerifyType
from open_fugu.training import accuracy_of, load_checkpoint, run_cma, save_checkpoint, train_trinity


class _FakeCoord:
    """Duck-typed coordinator: stores params, decides worker then verifier."""

    def __init__(self, n: int = 5):
        self.p = np.zeros(n)

    def get_params(self) -> np.ndarray:
        return self.p.copy()

    def set_params(self, v) -> None:
        self.p = np.asarray(v)

    def decide(self, text: str) -> tuple[int, str]:
        return (5, "verifier") if "worker" in text else (0, "worker")


def _worker_fn(idx, role, prompt):
    return "ACCEPT" if role == "verifier" else "\\boxed{42}"


def _math_problems(answers):
    return [
        Problem(id=f"m{i}", source="s", domain="math", question="q",
                verify_type=VerifyType.MATH, answer=a)
        for i, a in enumerate(answers)
    ]


def test_run_cma_minimizes_sphere():
    res = run_cma(np.ones(6), lambda x: float(np.sum(x ** 2)),
                  generations=40, popsize=12, sigma0=0.5, seed=0)
    assert res["best_loss"] < 0.05
    assert np.linalg.norm(res["best_x"]) < 0.2
    assert len(res["history"]) == 40


def test_accuracy_of_scores():
    co = _FakeCoord()
    assert accuracy_of(co, co.get_params(), _math_problems(["42", "42"]), worker_fn=_worker_fn) == 1.0
    assert accuracy_of(co, co.get_params(), _math_problems(["42", "0"]), worker_fn=_worker_fn) == 0.5
    assert accuracy_of(co, co.get_params(), _math_problems(["0", "0"]), worker_fn=_worker_fn) == 0.0


def test_train_trinity_wiring(tmp_path):
    ckpt = str(tmp_path / "sub" / "trinity.npy")
    out = train_trinity(_FakeCoord(), _math_problems(["42", "42"]),
                        generations=2, popsize=4, replicas=1,
                        worker_fn=_worker_fn, checkpoint_path=ckpt)
    assert len(out["best_params"]) == 5
    assert 0.0 <= out["best_accuracy"] <= 1.0
    assert len(out["history"]) == 2
    assert np.allclose(load_checkpoint(ckpt), out["best_params"])


class _ParamCoord:
    """Fake whose accuracy DEPENDS on params (non-flat landscape): it routes to
    the 'good' worker only when the params sum >= 0, so CMA has a real gradient."""

    def __init__(self, n: int = 5):
        self.p = np.zeros(n)

    def get_params(self) -> np.ndarray:
        return self.p.copy()

    def set_params(self, v) -> None:
        self.p = np.asarray(v)

    def decide(self, text: str) -> tuple[int, str]:
        if "worker" in text:  # a worker turn already happened -> verify it
            return (5, "verifier")
        return (0 if float(np.sum(self.p)) >= 0 else 1, "worker")


def _param_worker(idx, role, prompt):
    if role == "verifier":
        return "ACCEPT"
    return "\\boxed{42}" if idx == 0 else "\\boxed{0}"  # idx 0 correct, idx 1 wrong


def test_evaluate_population_parallel_matches_sequential():
    # The core correctness property of candidate-parallelism: for the SAME
    # population, fanning candidates across a replica pool must return exactly
    # the same losses (in order) as scoring them one at a time.
    from open_fugu.training.trinity_cma import _evaluate_population

    probs = _math_problems(["42"])  # acc 1.0 iff routed to worker idx 0
    # Candidates with distinct param sums -> distinct losses (-1.0 vs 0.0).
    X = [np.full(5, 1.0), np.full(5, -1.0), np.array([2.0, -1, -1, -1, -1]),
         np.full(5, -0.5), np.full(5, 0.5), np.full(5, -3.0)]

    common = dict(worker_fn=_param_worker, max_turns=5, ledger=None,
                  replicas=1, max_workers=1, breaker=None)
    seq = _evaluate_population([_ParamCoord()], X, probs,
                               candidate_workers=1, decide_lock=None, **common)
    par = _evaluate_population([_ParamCoord(), _ParamCoord(), _ParamCoord()], X, probs,
                               candidate_workers=3, decide_lock=None, **common)

    assert seq == par
    assert seq[0] == -1.0 and seq[1] == 0.0  # sanity: landscape is non-flat


def test_train_trinity_with_coord_pool_runs(tmp_path):
    # End-to-end smoke: the coord_pool path runs and returns a valid result.
    out = train_trinity(_ParamCoord(), _math_problems(["42"]),
                        generations=2, popsize=4, replicas=1,
                        worker_fn=_param_worker,
                        checkpoint_path=str(tmp_path / "pool.npy"),
                        coord_pool=[_ParamCoord(), _ParamCoord()],
                        candidate_workers=2)
    assert len(out["history"]) == 2
    assert out["best_accuracy"] == 1.0  # reachable: route to idx 0
