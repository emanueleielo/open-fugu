"""Tests for the concurrency layer: CircuitBreaker + parallel_map."""
from __future__ import annotations

import threading

import pytest

from open_fugu.workers import CircuitBreaker, CircuitBreakerOpen, CostLedger, parallel_map
from open_fugu.workers.cost import CallRecord


def test_breaker_trips_on_consecutive_and_resets():
    b = CircuitBreaker(failure_threshold=8)
    for _ in range(7):
        b.record_failure()
    assert not b.is_open
    b.record_success()  # resets consecutive counter
    for _ in range(7):
        b.record_failure()
    assert not b.is_open
    b.record_failure()  # 8th consecutive
    assert b.is_open
    with pytest.raises(CircuitBreakerOpen):
        b.check()


def test_breaker_total_cap():
    b = CircuitBreaker(failure_threshold=100, total_threshold=5)
    for _ in range(4):
        b.record_failure()
        b.record_success()  # never 5 consecutive, but 5 total trips
    assert not b.is_open
    b.record_failure()
    assert b.is_open


def test_parallel_map_preserves_order():
    out = parallel_map(lambda x: x * x, list(range(16)), max_workers=8)
    assert out == [i * i for i in range(16)]


def test_parallel_map_on_error_default():
    def fn(x):
        if x % 3 == 0:
            raise ValueError(x)
        return x

    out = parallel_map(fn, list(range(9)), max_workers=4, on_error=lambda x: -1)
    assert out == [-1, 1, 2, -1, 4, 5, -1, 7, 8]


def test_parallel_map_aborts_when_breaker_opens():
    # Without on_error the first fut.result() re-raises RuntimeError before the
    # main loop gets a chance to check breaker.is_open — a race that makes the
    # test emit RuntimeError instead of CircuitBreakerOpen nondeterministically.
    # on_error=lambda _: None lets _run_one absorb the exception (while still
    # recording the failure on the breaker) so the only exception path is the
    # deterministic breaker.check() call inside parallel_map.
    b = CircuitBreaker(failure_threshold=5)
    processed: list[int] = []

    def boom(x):
        processed.append(x)
        raise RuntimeError("fail")

    with pytest.raises(CircuitBreakerOpen):
        parallel_map(boom, list(range(200)), max_workers=8, breaker=b,
                     on_error=lambda _: None)
    # Aborted early: at least one task ran (to trip the breaker), but not all.
    assert 0 < len(processed) < 200


def test_cost_ledger_thread_safe():
    led = CostLedger()

    def hammer():
        for _ in range(500):
            led.add(CallRecord("qwen", 1, 1, 0.0))

    threads = [threading.Thread(target=hammer) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(led.records) == 10000
