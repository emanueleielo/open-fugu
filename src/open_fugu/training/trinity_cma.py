"""TRINITY sep-CMA-ES training loop (Phase 7.2).

Optimises the coordinator's flat parameter vector with separable CMA-ES
(diagonal covariance, O(n) — fits the ~18K coordinator params, as in the
paper). CMA-ES *minimises*, so we minimise ``-accuracy``.

`run_cma` is a thin, torch-free wrapper around pycma's ask/tell interface and
takes an arbitrary `loss_fn` (testable on toy functions). `train_trinity`
wires it to `make_fitness` and the coordinator.
"""
from __future__ import annotations

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import cma
import numpy as np

from open_fugu.data.schema import Problem
from open_fugu.training.trinity_fitness import accuracy_of, make_fitness
from open_fugu.workers.concurrency import CircuitBreaker
from open_fugu.workers.cost import CostLedger


def run_cma(
    x0: np.ndarray,
    loss_fn: Callable[[np.ndarray], float] | None = None,
    *,
    generations: int,
    popsize: int,
    sigma0: float = 0.3,
    seed: int = 0,
    log: Callable[[int, float, float], None] | None = None,
    eval_population: Callable[[list], list[float]] | None = None,
    on_gen: Callable[[int, np.ndarray], None] | None = None,
) -> dict:
    """Minimise with separable CMA-ES (diagonal covariance).

    Runs `generations` ask/tell iterations with population size `popsize`.
    Each generation's candidates are scored either one-at-a-time via `loss_fn`
    or, when `eval_population` is given, all at once (it receives the list of
    candidate vectors and returns their losses in order) — this is the seam used
    to evaluate the population concurrently across coordinator replicas.
    Calls ``log(gen, best_loss, mean_loss)`` once per generation if provided.
    Returns ``{"best_x", "best_loss", "history"}`` where history is a list of
    ``{"gen", "best_loss", "mean_loss"}`` dicts.
    """
    if loss_fn is None and eval_population is None:
        raise ValueError("provide either loss_fn or eval_population")
    es = cma.CMAEvolutionStrategy(
        list(x0),
        sigma0,
        {
            "CMA_diagonal": True,  # separable CMA-ES: diagonal covariance, O(n)
            "popsize": popsize,
            "seed": seed,
            "maxiter": generations,
            "verbose": -9,
        },
    )
    history: list[dict] = []
    for gen in range(generations):
        X = es.ask()
        if eval_population is not None:
            losses = eval_population(X)
        else:
            losses = [loss_fn(np.asarray(x)) for x in X]
        es.tell(X, losses)
        best_loss = float(es.result.fbest)
        mean_loss = float(np.mean(losses))
        history.append({"gen": gen, "best_loss": best_loss, "mean_loss": mean_loss})
        if log is not None:
            log(gen, best_loss, mean_loss)
        if on_gen is not None:  # e.g. checkpoint the best-so-far each generation
            on_gen(gen, np.asarray(es.result.xbest, dtype=float))
    return {
        "best_x": np.asarray(es.result.xbest, dtype=float),
        "best_loss": float(es.result.fbest),
        "history": history,
    }


def save_checkpoint(path: str, params: np.ndarray) -> None:
    """Save a parameter vector to `path` (.npy), creating the parent dir."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, np.asarray(params, dtype=float))


def load_checkpoint(path: str) -> np.ndarray:
    """Load a parameter vector saved by `save_checkpoint`."""
    return np.load(path)


def _evaluate_population(
    pool: list,
    X: list,
    problems: list[Problem],
    *,
    worker_fn: Callable | None,
    max_turns: int,
    ledger: CostLedger | None,
    replicas: int,
    max_workers: int,
    breaker: CircuitBreaker | None,
    candidate_workers: int,
    decide_lock: "threading.Lock | None",
    progress_cb: "Callable[[], None] | None" = None,
) -> list[float]:
    """Score a whole CMA population, fanning candidates across `pool` replicas.

    Each candidate's loss is ``-mean(accuracy)`` over `replicas` rollouts of the
    16-problem batch. Up to `candidate_workers` candidates are scored at once,
    each on a free coordinator replica drawn from a queue (so a replica is never
    used by two candidates simultaneously). Losses are returned in `X` order.
    A `CircuitBreakerOpen` raised inside any rollout propagates out so the run
    aborts cleanly.
    """
    available: "queue.Queue" = queue.Queue()
    for coord in pool:
        available.put(coord)
    losses: list[float] = [0.0] * len(X)

    def score(i: int, x) -> tuple[int, float]:
        coord = available.get()
        try:
            scores = [
                accuracy_of(
                    coord,
                    np.asarray(x),
                    problems,
                    worker_fn=worker_fn,
                    max_turns=max_turns,
                    ledger=ledger,
                    max_workers=max_workers,
                    breaker=breaker,
                    decide_lock=decide_lock,
                )
                for _ in range(replicas)
            ]
            loss = -float(np.mean(scores))
        finally:
            available.put(coord)
        if progress_cb is not None:
            progress_cb()
        return i, loss

    if candidate_workers <= 1:
        for i, x in enumerate(X):
            _, losses[i] = score(i, x)
        return losses

    with ThreadPoolExecutor(max_workers=candidate_workers) as ex:
        futures = [ex.submit(score, i, x) for i, x in enumerate(X)]
        for f in futures:
            i, loss = f.result()  # CircuitBreakerOpen propagates here
            losses[i] = loss
    return losses


def train_trinity(
    coordinator,
    problems: list[Problem],
    *,
    generations: int = 20,
    popsize: int = 32,
    replicas: int = 16,
    sigma0: float = 0.3,
    seed: int = 0,
    max_turns: int = 5,
    worker_fn: Callable | None = None,
    ledger: CostLedger | None = None,
    max_workers: int = 1,
    breaker: CircuitBreaker | None = None,
    checkpoint_path: str = "checkpoints/trinity_best.npy",
    coord_pool: list | None = None,
    candidate_workers: int | None = None,
) -> dict:
    """Train the TRINITY coordinator with sep-CMA-ES on `problems`.

    Optimises ``coordinator.get_params()`` to maximise mean accuracy (CMA-ES
    minimises ``-accuracy``). Per generation, prints best accuracy and, if a
    `ledger` is given, cumulative cost so the run can be watched live. On
    finish, loads the best vector into `coordinator`, checkpoints it, and
    returns ``{"best_params", "best_accuracy", "history", "num_params"}``.

    Concurrency has two independent levels, both API-bound:
      * `max_workers > 1` fans a *single* candidate's batch problems across
        threads (worker API calls overlap);
      * `coord_pool` (a list of identical coordinator replicas) evaluates
        *several candidates at once*, one per replica — the dominant speed-up,
        since the 32 candidates would otherwise run in sequence. Effective API
        concurrency is ``len(coord_pool) * max_workers``. On GPU a single shared
        `decide_lock` serializes all replica forwards (CUDA thread-safety) while
        the slow API calls still run fully in parallel.

    A `CircuitBreaker` guards real runs — if none is given, a default one is
    created. If it trips (e.g. the API starts returning 429s), `CircuitBreakerOpen`
    propagates out so the run aborts cleanly; it is deliberately NOT swallowed.
    """
    if breaker is None:
        breaker = CircuitBreaker()
    pool = coord_pool or [coordinator]
    cw = min(candidate_workers or len(pool), len(pool))

    # No GLOBAL decide lock: that would serialize the forwards of ALL replicas
    # and throttle throughput to a single coordinator (measured: a global lock
    # capped a 64-wide run at ~0.7 calls/s). Instead pass decide_lock=None so
    # `accuracy_of` creates a PER-replica lock — each replica's own inner threads
    # serialize on it (a shared module isn't forward-safe from two threads), but
    # different replicas run concurrently. Concurrent forwards on *distinct*
    # modules on one CUDA device are safe (standard data-parallel inference).
    decide_lock = None

    x0 = coordinator.get_params()

    # Intra-generation progress: print as each candidate finishes so a long paid
    # run stays observable between the once-per-gen accuracy lines below. Counters
    # only (no effect on losses); the lock makes the bump/print safe under the
    # candidate ThreadPoolExecutor.
    prog = {"gen": 0, "done": 0}
    prog_lock = threading.Lock()

    def progress_cb() -> None:
        with prog_lock:
            prog["done"] += 1
            gen, done = prog["gen"], prog["done"]
        extra = (
            f" | cum ${ledger.total_usd():.3f} | calls {len(ledger.records)}"
            if ledger is not None else ""
        )
        print(f"  gen {gen:>3} · cand {done:>2}/{popsize} done{extra}", flush=True)

    def eval_population(X: list) -> list[float]:
        with prog_lock:
            prog["done"] = 0
        out = _evaluate_population(
            pool,
            X,
            problems,
            worker_fn=worker_fn,
            max_turns=max_turns,
            ledger=ledger,
            replicas=replicas,
            max_workers=max_workers,
            breaker=breaker,
            candidate_workers=cw,
            decide_lock=decide_lock,
            progress_cb=progress_cb,
        )
        with prog_lock:
            prog["gen"] += 1
        return out

    def log(gen: int, best_loss: float, mean_loss: float) -> None:
        line = f"gen {gen:>3} | best acc {-best_loss:.4f} | mean acc {-mean_loss:.4f}"
        if ledger is not None:
            line += f" | cost ${ledger.total_usd():.4f}"
        print(line, flush=True)

    # Checkpoint the best-so-far each generation so a long paid run survives a
    # crash / preemption (otherwise the only save is at the very end).
    def on_gen(_gen: int, best_so_far: np.ndarray) -> None:
        save_checkpoint(checkpoint_path, best_so_far)

    result = run_cma(
        x0,
        generations=generations,
        popsize=popsize,
        sigma0=sigma0,
        seed=seed,
        log=log,
        eval_population=eval_population,
        on_gen=on_gen,
    )
    best_x = result["best_x"]
    coordinator.set_params(best_x)
    save_checkpoint(checkpoint_path, best_x)
    return {
        "best_params": best_x,
        "best_accuracy": -result["best_loss"],
        "history": result["history"],
        "num_params": len(x0),
    }
