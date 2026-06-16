"""Worker layer: unified interface over direct provider keys + OpenRouter, with rate-limiting, caching and per-call cost logging."""
from __future__ import annotations

from open_fugu.workers.client import build_chat_model, route_backend, worker
from open_fugu.workers.concurrency import CircuitBreaker, CircuitBreakerOpen, parallel_map
from open_fugu.workers.cost import (
    CallRecord,
    CostLedger,
    call_worker,
    disable_cache,
    enable_cache,
)

__all__ = [
    "worker",
    "call_worker",
    "build_chat_model",
    "route_backend",
    "CallRecord",
    "CostLedger",
    "enable_cache",
    "disable_cache",
    "CircuitBreaker",
    "CircuitBreakerOpen",
    "parallel_map",
]
