"""TRINITY CMA-ES fitness: STEP 1 = pure accuracy (faithful to paper).

Paper §4 / STEP 1: the fitness is R∈{0,1} accuracy averaged over the
evaluation batch and, for noise reduction, over m independent replicas
(worker calls are stochastic — same params may score differently across
runs, so the paper averages over m rollouts).

STEP 2 (cost-aware fitness with a λ·cost penalty term) is deferred.
No implementation here; see Phase 8 / Step 2 discussion in the design doc.

Note for callers: CMA-ES *minimises* the objective. `make_fitness` returns
ACCURACY (higher = better). The Phase 7.2 training loop is responsible for
negating the result (i.e. passing ``-f(params)`` to the CMA-ES solver) so
that minimising the negated value is equivalent to maximising accuracy.
"""
from __future__ import annotations

import threading
from typing import Callable

import numpy as np

from open_fugu.data.schema import Problem
from open_fugu.eval.verify import verify
from open_fugu.scaffold.trinity_loop import run_trinity
from open_fugu.workers.concurrency import CircuitBreaker, parallel_map
from open_fugu.workers.cost import CostLedger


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
) -> float:
    """Run TRINITY on each problem with `params` and return mean accuracy.

    Loads `params` into `coordinator` (via `set_params`), then runs the TRINITY
    loop for each problem using `coordinator.decide` as the routing function.
    Scores each answer with `verify` and returns the mean over `problems`.

    `coordinator` is duck-typed: anything with `.set_params(np.ndarray)` and
    `.decide(str) -> (int, str)` works — no torch dependency at this call site.
    `worker_fn` is injectable for tests; None falls through to trinity_loop's
    real worker (which makes live API calls).

    With `max_workers > 1` the (independent) problems are evaluated concurrently
    via `parallel_map`: the slow worker API calls overlap, while `coordinator
    .decide` (a torch forward on a shared module) is serialized behind a lock so
    only the fast 0.6B forwards are exclusive. A failed rollout scores 0.0 but
    still records a failure on the `breaker`, which aborts the run if it trips.
    """
    coordinator.set_params(params)
    if not problems:
        return 0.0

    if max_workers > 1:
        # torch CPU inference is thread-safe, so `decide` can run concurrently and
        # the worker threads' (slow) API calls overlap fully. On MPS/CUDA a forward
        # from a worker thread is unsafe (MPS crashes), so serialize it behind a
        # lock. When several coordinator replicas are evaluated in parallel (GPU
        # candidate-parallelism), the caller passes a single shared `decide_lock`
        # so *all* GPU forwards are serialized across replicas.
        if decide_lock is not None:
            lock = decide_lock
        else:
            dev = getattr(coordinator, "device_", None)
            on_cpu = getattr(dev, "type", str(dev)) == "cpu"
            lock = None if on_cpu else threading.Lock()

        if lock is None:
            decide_fn = coordinator.decide
        else:

            def decide_fn(condensed: str):
                with lock:
                    return coordinator.decide(condensed)

        def score_one(problem: Problem) -> float:
            answer = run_trinity(
                problem.question,
                decide_fn,
                worker_fn=worker_fn,
                max_turns=max_turns,
                ledger=ledger,
            )
            return verify(problem, answer)

        scores = parallel_map(
            score_one,
            problems,
            max_workers=max_workers,
            breaker=breaker,
            on_error=lambda problem: 0.0,
        )
        return sum(scores) / len(problems)

    total = 0.0
    for problem in problems:
        answer = run_trinity(
            problem.question,
            coordinator.decide,
            worker_fn=worker_fn,
            max_turns=max_turns,
            ledger=ledger,
        )
        total += verify(problem, answer)
    return total / len(problems)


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
    """Return a fitness callable f(params) -> float ∈ [0, 1] (accuracy).

    The returned function averages `accuracy_of` over `replicas` independent
    calls. Because worker calls are stochastic, the same `params` can yield
    different scores across runs; averaging over m replicas reduces that noise
    (the paper's "m-replica" fitness). With deterministic fakes (`replicas` > 1
    returns the same value each replica, so the mean is unchanged).

    IMPORTANT — CMA-ES minimises: the Phase 7.2 training loop must negate the
    returned value before passing it to the CMA-ES solver:
        loss = -fitness(params)   # passed to cma.fmin or equivalent
    """

    def fitness(params: np.ndarray) -> float:
        scores = [
            accuracy_of(
                coordinator,
                params,
                problems,
                worker_fn=worker_fn,
                max_turns=max_turns,
                ledger=ledger,
                max_workers=max_workers,
                breaker=breaker,
            )
            for _ in range(replicas)
        ]
        return float(np.mean(scores))

    return fitness
