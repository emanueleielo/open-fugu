"""Tests for TRINITY training: sep-CMA-ES engine + fitness wiring (torch-free).

The real coordinator (torch + 0.6B model) is exercised in the mini-run, not here;
these use duck-typed fakes so the suite stays fast and dependency-light.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
pytest.importorskip("torch")

from open_fugu.data.schema import Problem, VerifyType
from open_fugu.training import (
    accuracy_of,
    agent_entropy,
    cma_lambda,
    evaluate_candidate,
    load_checkpoint,
    run_cma,
    train_trinity,
)


class _FakeCoord:
    """Duck-typed coordinator: stores params, decides worker then verifier."""

    def __init__(self, n: int = 5):
        self.p = np.zeros(n)

    def get_params(self) -> np.ndarray:
        return self.p.copy()

    def set_params(self, v) -> None:
        self.p = np.asarray(v)

    def decide(self, text: str) -> tuple[int, str]:
        # Verify once a solver answered (its reference_thought is in the obs O_k).
        return (5, "verifier") if "reference_thought" in text else (0, "worker")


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


# ---------------------------------------------------------------------------
# Phase C: agent-diversity entropy, candidate fitness, CMA λ
# ---------------------------------------------------------------------------

def test_agent_entropy_known_distributions():
    assert agent_entropy([]) == 0.0
    assert agent_entropy([3, 3, 3]) == 0.0                    # collapse -> 0
    assert agent_entropy([0, 1]) == pytest.approx(math.log(2))  # uniform 2 -> ln2
    assert agent_entropy([0, 1, 2, 3]) == pytest.approx(math.log(4))  # uniform 4 -> ln4
    # skewed is between 0 and ln(k)
    h = agent_entropy([0, 0, 0, 1])
    assert 0.0 < h < math.log(2)


def test_cma_lambda_matches_pycma_default():
    # 4 + floor(3 ln N): N=19456 -> 33 (the paper's "λ≈32"); small N -> small λ.
    assert cma_lambda(19456) == 33
    assert cma_lambda(14336) == 4 + int(math.floor(3 * math.log(14336)))


def test_evaluate_candidate_fitness_assembly():
    """fitness = accuracy + w_div·H(agents) + w_turn·T̄, pooled over rollouts."""
    co = _FakeCoord()  # worker(0) then verifier(5) -> agents {0,5}, 2 turns
    # correct answer -> accuracy 1.0; agents {0,5} pooled over the batch.
    out = evaluate_candidate(
        co, co.get_params(), _math_problems(["42", "42"]),
        worker_fn=_worker_fn, w_div=0.15, w_turn=0.10, turn_norm=1.0,
    )
    assert out["accuracy"] == 1.0
    assert out["mean_turns"] == 2.0
    # two problems, each selects agents [0, 5] -> uniform over {0,5} -> H = ln2
    assert out["entropy"] == pytest.approx(math.log(2))
    expected = 1.0 + 0.15 * math.log(2) + 0.10 * 2.0
    assert out["fitness"] == pytest.approx(expected)
    # each of 2 problems runs worker then verifier -> 2 of each role pooled
    assert out["role_counts"] == {"worker": 2, "verifier": 2}


def test_cold_terminate_not_counted_in_diversity_or_turns():
    """A cold-verify-terminate is a no-op turn (no worker dispatched): it must
    contribute NO agent selection and NO turn to the candidate's shaping, else it
    fabricates diversity and masks agent collapse (reviewer MAJOR finding)."""

    class _ColdCoord:
        n_models = 4

        def __init__(self):
            self.p = np.zeros(5)

        def get_params(self):
            return self.p.copy()

        def set_params(self, v):
            self.p = np.asarray(v)

        def decide(self, text):
            return (2, "verifier")  # always verify before any solver -> cold

    co = _ColdCoord()
    out = evaluate_candidate(
        co, co.get_params(), _math_problems(["42", "42"]),
        worker_fn=_worker_fn, w_div=0.15, w_turn=0.10,
    )
    assert out["entropy"] == 0.0      # no real agent selection -> no false diversity
    assert out["mean_turns"] == 0.0   # the aborted verifier turn is not counted
    assert out["accuracy"] == 0.0     # empty answers -> wrong
    assert out["fitness"] == 0.0      # no accuracy, no shaping
    # ...but role observability DOES record the (cold) verifier selection, so the
    # GO/NO-GO gate can see the policy is picking verifier (just too early).
    assert out["role_counts"] == {"verifier": 2}


def test_evaluate_candidate_survives_worker_failures():
    """A failed rollout on the parallel path must not crash agent/role pooling.

    Regression: the on_error fallback stat was missing the 'roles' key, so a single
    flaky worker (e.g. a JSONDecodeError) KeyError'd the whole population eval and
    killed a paid training run at gen 0.
    """
    co = _FakeCoord()

    def boom(idx, role, prompt):
        raise ValueError("simulated worker failure")

    out = evaluate_candidate(
        co, co.get_params(), _math_problems(["42", "42"]),
        worker_fn=boom, max_workers=2,  # >1 -> parallel_map + on_error path
    )
    assert out["accuracy"] == 0.0
    assert out["entropy"] == 0.0
    assert out["mean_turns"] == 0.0
    assert out["role_counts"] == {}
    assert out["fitness"] == 0.0


def test_evaluate_candidate_shaping_off_equals_accuracy():
    co = _FakeCoord()
    out = evaluate_candidate(
        co, co.get_params(), _math_problems(["42", "0"]),
        worker_fn=_worker_fn, w_div=0.0, w_turn=0.0,
    )
    assert out["fitness"] == out["accuracy"] == 0.5  # one correct, one wrong (binary)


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
        if "reference_thought" in text:  # a solver already answered -> verify it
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

    # Shaping off (w_div=w_turn=0) so loss == -accuracy, isolating the
    # parallelism invariant from the diversity/turn bonuses.
    common = dict(worker_fn=_param_worker, max_turns=5, ledger=None,
                  replicas=1, max_workers=1, breaker=None,
                  w_div=0.0, w_turn=0.0)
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
