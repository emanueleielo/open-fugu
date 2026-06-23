"""TRINITY CMA-ES fitness: terminal task reward + candidate-level shaping.

**Reward** (per rollout) is selectable via ``FUGU_REWARD_MODE=binary|discretized``,
**default ``binary``** (paper-faithful):

* ``binary`` — the PAPER-FAITHFUL terminal reward R(τ)∈{0,1} (arXiv:2512.04695 §2:
  "A terminal reward R(τ)∈{0,1} is revealed at the end"). Correct → 1.0, wrong →
  0.0. No partial credit, no early-accept bonus. The multi-role policy emerges
  from this binary signal **plus the thinker's suggested_role/suggestion control
  channel** (see ``trinity_loop``), via sep-CMA-ES.

* ``discretized`` — RETIRED deviation (kept selectable for A/B only): {1, 0.5, 0}.
  1.0 = correct AND early-accept, 0.5 = correct but budget exhausted, raw*0.5 =
  wrong. This was a wrong guess at a role-emergence mechanism; the real system
  uses the binary reward + control channel instead. Do not use for new runs.

**Candidate fitness** (``evaluate_candidate``) is the real sep-CMA-ES objective
from the released training log (``es_log.json`` [DATA]):

    J(x) = mean_reward  +  w_div·H(agents)  +  w_turn·T̄

* ``mean_reward`` — mean terminal reward over **all R_rep × batch rollouts** of
  the candidate.
* ``w_div·H(agents)`` — the diversity-entropy bonus. ``H`` is the Shannon entropy
  (nats) of the **AGENT-selection** distribution, pooled across **all** of the
  candidate's rollouts (ONE entropy per candidate, not per-rollout-then-averaged).
  This is anti-collapse on the **MODEL** (don't always pick one LLM), NOT on the
  role. ``w_div=0.15`` [DATA].
* ``w_turn·T̄`` — the turn term; ``T̄`` is the mean turn count over the rollouts.
  ``w_turn=0.10`` [DATA]; its **sign and normalization are [INFER]** in the
  reference, so both are knobs (``w_turn`` may be negative; ``turn_norm`` divides
  ``T̄``) for A/B.

``accuracy_of`` still returns plain mean ACCURACY (one batch pass) and is the
torch-free, duck-typed building block. CMA-ES *minimises*; the training loop
negates the fitness.
"""
from __future__ import annotations

import math
import os
import threading
from collections import Counter
from typing import Callable

import numpy as np

from open_fugu.data.schema import Problem
from open_fugu.eval.verify import verify
from open_fugu.scaffold.trinity_loop import run_trinity
from open_fugu.workers.concurrency import CircuitBreaker, parallel_map
from open_fugu.workers.cost import CostLedger

# Default shaping weights — real values from es_log.json [DATA]. Overridable per
# call or via env (FUGU_W_DIV / FUGU_W_TURN / FUGU_TURN_NORM).
W_DIV_DEFAULT = 0.15
W_TURN_DEFAULT = 0.10
TURN_NORM_DEFAULT = 1.0


def _reward_score(raw: float, accepted: bool, mode: str = "binary") -> float:
    """Map a rollout's correctness + early-accept flag to a scalar reward.

    `raw` is `verify`'s score in [0, 1] (MATH/MCQ: 1.0 or 0.0; CODE: fraction of
    tests passed). `accepted` is whether a verifier emitted ACCEPT before max_turns.

      * mode="binary"      -> 1.0 if correct else 0.0   (paper-faithful R∈{0,1})
      * mode="discretized" -> 1.0 correct+accept · 0.5 correct · raw*0.5 wrong
    """
    correct = raw >= 1.0
    if mode == "binary":
        return 1.0 if correct else 0.0
    if correct and accepted:
        return 1.0
    if correct:
        return 0.5
    return raw * 0.5


def agent_entropy(agent_ids: list[int], n_agents: int | None = None) -> float:
    """Shannon entropy (nats) of the empirical agent-selection distribution.

    ``H = -Σ_i p_i ln p_i`` over the agents actually selected across a candidate's
    rollouts. 0.0 for an empty pool or an all-one-agent pool (collapse); maximal
    (``ln k``) for a uniform spread over ``k`` distinct agents. ``n_agents`` is
    accepted for API symmetry with the reference's ``_calculate_diversity_metrics``
    but not required — entropy of the observed distribution needs no support size.
    """
    if not agent_ids:
        return 0.0
    counts: dict[int, int] = {}
    for a in agent_ids:
        counts[a] = counts.get(a, 0) + 1
    total = len(agent_ids)
    h = 0.0
    for c in counts.values():
        p = c / total
        h -= p * math.log(p)
    return h


def _make_decide_fn(coordinator, max_workers: int, decide_lock):
    """Build the (possibly lock-guarded) decide function for a coordinator.

    On a multi-worker batch the worker API calls overlap, but a torch forward on
    a shared module from two threads is unsafe on MPS/CUDA, so `decide` is
    serialized behind a lock there. A caller-supplied `decide_lock` (shared across
    GPU replicas) takes precedence; otherwise a per-coordinator lock is used
    (skipped on CPU, where concurrent forwards are safe).
    """
    if max_workers <= 1:
        return coordinator.decide
    if decide_lock is not None:
        lock = decide_lock
    else:
        dev = getattr(coordinator, "device_", None)
        on_cpu = getattr(dev, "type", str(dev)) == "cpu"
        lock = None if on_cpu else threading.Lock()
    if lock is None:
        return coordinator.decide

    def decide_fn(condensed: str):
        with lock:
            return coordinator.decide(condensed)

    return decide_fn


def _rollout_stats(
    problem: Problem,
    decide_fn: Callable,
    *,
    worker_fn: Callable | None,
    max_turns: int,
    ledger: CostLedger | None,
    mode: str,
) -> dict:
    """Run one TRINITY rollout; return ``{reward, agents, turns}``.

    ``agents`` is the list of selected model indices over the rollout's turns
    (from the routing trace) — the raw material for the agent-diversity entropy —
    and ``turns`` is the turn count.
    """
    trace: list = []
    answer, accepted = run_trinity(
        problem.as_prompt(),
        decide_fn,
        worker_fn=worker_fn,
        max_turns=max_turns,
        ledger=ledger,
        trace=trace,
        return_accepted=True,
    )
    reward = _reward_score(verify(problem, answer), accepted, mode)
    # A cold-terminate (verifier picked before any solver answer) is a no-op turn:
    # no worker is dispatched. The reference never adds the aborted verifier to the
    # turn list, so it must contribute NO agent selection and NO turn — otherwise it
    # would inflate the agent-diversity entropy and mask genuine agent collapse.
    real = [rec for rec in trace if not rec.get("cold_terminate")]
    agents = [rec["model"] for rec in real]
    # Roles from the FULL trace (incl. a cold-verify selection) — observability of
    # which roles the policy actually picks (the GO/NO-GO "thinker%>0 & verifier
    # used" gate). Distinct from `agents`/`turns`, which exclude no-op cold turns
    # so they don't inflate the fitness shaping.
    roles = [rec["role"] for rec in trace]
    return {"reward": reward, "agents": agents, "roles": roles, "turns": len(real)}


def _batch_stats(
    coordinator,
    params: np.ndarray,
    problems: list[Problem],
    *,
    worker_fn: Callable | None,
    max_turns: int,
    ledger: CostLedger | None,
    max_workers: int,
    breaker: CircuitBreaker | None,
    decide_lock,
    mode: str,
) -> list[dict]:
    """One pass over `problems`: load `params`, return per-problem rollout stats.

    Shares the set_params + decide-lock + concurrency machinery that both
    `accuracy_of` (mean reward) and `evaluate_candidate` (shaped fitness) build on.
    A failed rollout (the breaker still records the failure) yields a zero-reward,
    no-turn stat so the batch length is preserved.
    """
    coordinator.set_params(params)
    if not problems:
        return []
    decide_fn = _make_decide_fn(coordinator, max_workers, decide_lock)

    def one(problem: Problem) -> dict:
        return _rollout_stats(
            problem, decide_fn, worker_fn=worker_fn, max_turns=max_turns,
            ledger=ledger, mode=mode,
        )

    if max_workers > 1:
        return parallel_map(
            one, problems, max_workers=max_workers, breaker=breaker,
            # A failed rollout still yields a full-shaped stat (empty agents/roles,
            # zero turns/reward) so downstream pooling never KeyErrors.
            on_error=lambda problem: {"reward": 0.0, "agents": [], "roles": [], "turns": 0},
        )
    return [one(problem) for problem in problems]


def accuracy_of(
    coordinator,
    params: np.ndarray,
    problems: list[Problem],
    *,
    worker_fn: Callable | None = None,
    max_turns: int = 5,
    ledger: CostLedger | None = None,
    max_workers: int = 1,
    breaker: CircuitBreaker | None = None,
    decide_lock: "threading.Lock | None" = None,
    reward_mode: str | None = None,
) -> float:
    """Run TRINITY on each problem with `params` and return mean accuracy.

    Loads `params` into `coordinator` (via `set_params`), runs the TRINITY loop
    for each problem using `coordinator.decide` as the routing function, scores
    each answer with `verify`/`_reward_score`, and returns the mean over
    `problems`.

    `reward_mode` selects the reward map (see `_reward_score`); None reads
    ``FUGU_REWARD_MODE`` (**default "binary"**). `coordinator` is duck-typed:
    anything with `.set_params(np.ndarray)` and `.decide(str) -> (int, str)`
    works. `worker_fn` is injectable for tests; None falls through to the real
    (live-API) worker. With `max_workers > 1` the problems are evaluated
    concurrently while `decide` is serialized behind a lock.
    """
    mode = reward_mode or os.getenv("FUGU_REWARD_MODE", "binary")
    stats = _batch_stats(
        coordinator, params, problems, worker_fn=worker_fn, max_turns=max_turns,
        ledger=ledger, max_workers=max_workers, breaker=breaker,
        decide_lock=decide_lock, mode=mode,
    )
    if not stats:
        return 0.0
    return sum(s["reward"] for s in stats) / len(stats)


def evaluate_candidate(
    coordinator,
    params: np.ndarray,
    problems: list[Problem],
    *,
    replicas: int = 1,
    worker_fn: Callable | None = None,
    max_turns: int = 5,
    ledger: CostLedger | None = None,
    max_workers: int = 1,
    breaker: CircuitBreaker | None = None,
    decide_lock=None,
    reward_mode: str | None = None,
    w_div: float | None = None,
    w_turn: float | None = None,
    turn_norm: float | None = None,
) -> dict:
    """Score one CMA candidate: mean reward + agent-diversity + turn shaping.

    Runs the `problems` batch `replicas` times (the paper's R_rep replicated
    rollouts), pools EVERY rollout's stats, and assembles the real sep-CMA-ES
    fitness::

        fitness = accuracy + w_div · H(agents)  + w_turn · (T̄ / turn_norm)

    where the entropy ``H`` is computed **once** over the agent ids pooled across
    all rollouts (anti-MODEL-collapse), and ``T̄`` is the mean turn count. Returns
    ``{"accuracy", "entropy", "mean_turns", "fitness"}``. `w_div`/`w_turn`/
    `turn_norm` default to the env (``FUGU_W_DIV`` 0.15, ``FUGU_W_TURN`` 0.10,
    ``FUGU_TURN_NORM`` 1.0); the turn term's sign/normalization are [INFER], hence
    knobs. CMA-ES minimises, so the caller negates ``fitness``.
    """
    mode = reward_mode or os.getenv("FUGU_REWARD_MODE", "binary")
    w_div = float(os.getenv("FUGU_W_DIV", W_DIV_DEFAULT)) if w_div is None else w_div
    w_turn = float(os.getenv("FUGU_W_TURN", W_TURN_DEFAULT)) if w_turn is None else w_turn
    turn_norm = (
        float(os.getenv("FUGU_TURN_NORM", TURN_NORM_DEFAULT))
        if turn_norm is None else turn_norm
    )

    all_stats: list[dict] = []
    for _ in range(max(1, replicas)):
        all_stats.extend(
            _batch_stats(
                coordinator, params, problems, worker_fn=worker_fn,
                max_turns=max_turns, ledger=ledger, max_workers=max_workers,
                breaker=breaker, decide_lock=decide_lock, mode=mode,
            )
        )
    if not all_stats:
        return {"accuracy": 0.0, "entropy": 0.0, "mean_turns": 0.0,
                "fitness": 0.0, "role_counts": {}}

    # `.get(...)` defensively: a failed-rollout stat (or any future variant) must
    # never KeyError the whole population evaluation.
    accuracy = sum(s.get("reward", 0.0) for s in all_stats) / len(all_stats)
    pooled_agents = [a for s in all_stats for a in s.get("agents", [])]
    n_agents = getattr(coordinator, "n_models", None)
    entropy = agent_entropy(pooled_agents, n_agents)
    mean_turns = sum(s.get("turns", 0) for s in all_stats) / len(all_stats)
    role_counts = dict(Counter(r for s in all_stats for r in s.get("roles", [])))
    norm = turn_norm if turn_norm else 1.0
    fitness = accuracy + w_div * entropy + w_turn * (mean_turns / norm)
    return {
        "accuracy": accuracy,
        "entropy": entropy,
        "mean_turns": mean_turns,
        "fitness": fitness,
        "role_counts": role_counts,
    }


def make_fitness(
    coordinator,
    problems: list[Problem],
    *,
    replicas: int = 1,
    worker_fn: Callable | None = None,
    max_turns: int = 5,
    ledger: CostLedger | None = None,
    max_workers: int = 1,
    breaker: CircuitBreaker | None = None,
) -> Callable[[np.ndarray], float]:
    """Return a legacy fitness callable f(params) -> ACCURACY ∈ [0, 1].

    Averages `accuracy_of` over `replicas`. This is the accuracy-only helper kept
    for backward compatibility; the real training objective (with the diversity +
    turn shaping) is `evaluate_candidate`, which the sep-CMA-ES loop uses directly.

    IMPORTANT — CMA-ES minimises: negate before passing to the solver.
    """

    def fitness(params: np.ndarray) -> float:
        scores = [
            accuracy_of(
                coordinator, params, problems, worker_fn=worker_fn,
                max_turns=max_turns, ledger=ledger, max_workers=max_workers,
                breaker=breaker,
            )
            for _ in range(replicas)
        ]
        return float(np.mean(scores))

    return fitness
