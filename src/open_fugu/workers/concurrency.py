"""Thread-safe primitives for running worker rollouts concurrently.

A TRINITY fitness evaluation runs the cyclic loop over a batch of INDEPENDENT
problems. The expensive part is the worker API call (~9.4s each), so the batch
is fanned out across threads — but always UNDER the module-level
`InMemoryRateLimiter` in `workers.client` (rps cap), with `max_workers` as the
concurrency knob beneath that cap.

`CircuitBreaker` aborts the whole run cleanly when the API starts failing
(429 / quota / outage) instead of burning time and money, and `parallel_map`
runs the fan-out while preserving input order and honouring the breaker.
"""
from __future__ import annotations

import logging
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable, Iterable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")


class CircuitBreakerOpen(Exception):
    """Raised when the breaker has tripped and further calls are refused."""


class CircuitBreaker:
    """Trip after consecutive failures (or a cumulative cap) and stay open.

    Minimal by design: it trips on `failure_threshold` *consecutive* failures or,
    if set, on `total_threshold` cumulative failures, and then stays open. There
    is no half-open state or auto-reset — once open it stays open until the run
    aborts. Auto-recovery is left as future work.

    Thread-safe: all counters live under a single lock.
    """

    def __init__(
        self,
        failure_threshold: int = 8,
        total_threshold: int | None = None,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.total_threshold = total_threshold
        self._consecutive = 0
        self._total = 0
        self._open = False
        self._lock = threading.Lock()

    def record_success(self) -> None:
        """Reset the consecutive-failure counter (cumulative count is kept)."""
        with self._lock:
            self._consecutive = 0

    def record_failure(self) -> None:
        """Count a failure; open the breaker if a threshold is reached."""
        with self._lock:
            self._consecutive += 1
            self._total += 1
            if self._consecutive >= self.failure_threshold:
                self._open = True
            if self.total_threshold is not None and self._total >= self.total_threshold:
                self._open = True

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open

    def check(self) -> None:
        """Raise `CircuitBreakerOpen` if the breaker has tripped."""
        with self._lock:
            if self._open:
                raise CircuitBreakerOpen(
                    f"circuit breaker open after {self._consecutive} consecutive "
                    f"failures ({self._total} total); aborting run"
                )


def parallel_map(
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    max_workers: int,
    breaker: CircuitBreaker | None = None,
    on_error: Callable[[T], R] | None = None,
) -> list[R]:
    """Run `fn(item)` over `items` concurrently, preserving input order.

    Results are returned in the same order as `items`. On a per-item exception:
    record a failure on `breaker` (if given) and either store `on_error(item)`
    (if callable) or re-raise. After any completion, if the breaker is open,
    stop scheduling, cancel pending futures, and raise `CircuitBreakerOpen` so a
    failing API aborts the whole run instead of grinding on.

    `max_workers` must be >= 1; with `max_workers == 1` it runs sequentially
    (still honouring `breaker` and `on_error`).
    """
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    items = list(items)
    results: list[R] = [None] * len(items)  # type: ignore[list-item]

    if max_workers == 1:
        for i, item in enumerate(items):
            results[i] = _run_one(fn, item, breaker, on_error)
            if breaker is not None and breaker.is_open:
                breaker.check()
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_run_one, fn, item, breaker, on_error): i
                   for i, item in enumerate(items)}
        pending = set(futures)
        try:
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                # If the breaker tripped, abort BEFORE reading results — a raw
                # re-raise from a no-`on_error` future must not mask the abort.
                if breaker is not None and breaker.is_open:
                    for fut in pending:
                        fut.cancel()
                    breaker.check()
                for fut in done:
                    results[futures[fut]] = fut.result()
        finally:
            # Ensure no future outlives this call if we exit early.
            for fut in pending:
                fut.cancel()
    return results


def _run_one(
    fn: Callable[[T], R],
    item: T,
    breaker: CircuitBreaker | None,
    on_error: Callable[[T], R] | None,
) -> R:
    """Run `fn(item)`, updating the breaker and applying `on_error` on failure."""
    try:
        result = fn(item)
    except Exception as exc:
        # Surface WHAT failed: the training loop swallows worker errors via
        # `on_error` (scoring 0.0), so without this line failures are invisible
        # and a breaker trip is undiagnosable. One line per failed item.
        logger.warning("[worker-fail] %s: %s", type(exc).__name__, str(exc)[:160])
        if breaker is not None:
            breaker.record_failure()
        if on_error is not None:
            return on_error(item)
        raise
    if breaker is not None:
        breaker.record_success()
    return result
