"""Token + cost accounting for worker calls, plus an opt-in response cache.

`call_worker()` is the measured cousin of `client.worker()`: it invokes a worker
inside LangChain's usage-metadata callback, reads the real input/output token
counts, prices them via `pool.call_cost_usd`, and returns a `CallRecord` that
carries both the numbers and the response text. A `CostLedger` accumulates those
records for per-run / per-model spend reporting (used by training + eval).

Pricing is NEVER duplicated here — we reuse `pool.call_cost_usd`, the single
source of truth for $/token.

⚠️ Caching: see `enable_cache` — it is OFF by default and MUST stay off for
sampling/rollout calls, or it would collapse rollout diversity. Read its
docstring before turning it on.
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import os
import threading
import time
from dataclasses import dataclass, field

from langchain_core.caches import InMemoryCache
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.globals import set_llm_cache
from langchain_core.messages import HumanMessage, SystemMessage

from open_fugu.pool import POOL_BY_ID, WorkerSpec, call_cost_usd
from open_fugu.workers.client import OR_KEYS, apply_no_think, build_chat_model, route_backend
from open_fugu.workers.keyring import looks_like_credit_exhaustion

# Persistent SQLite cache lives in langchain_community, which is optional here.
# Detect it at import time so `enable_cache(path=...)` can use it when present
# and fall back cleanly when not (no in-function imports either way).
_HAS_SQLITE_CACHE = importlib.util.find_spec("langchain_community") is not None

if _HAS_SQLITE_CACHE:
    from langchain_community.cache import SQLiteCache
else:  # pragma: no cover - exercised only when langchain_community is absent
    SQLiteCache = None  # type: ignore[assignment]

# Hard wall-clock cap per worker call, independent of the provider SDK's own
# request timeout. Some SDKs (notably the Anthropic direct path) do NOT reliably
# abort a stuck connection on their configured timeout, which hangs a worker
# thread forever and stalls the whole concurrent run. We run each call in a side
# thread and abandon it past this cap, turning a hang into an ordinary failure
# the circuit breaker absorbs. Sized above the 90s request timeout × retries so
# a legitimately slow/retrying call is never killed; this is only the backstop
# for the pathological "never returns" case.
_HARD_CALL_TIMEOUT = 240.0
# Pool sized well above the 64-wide run concurrency so the rare leaked hung
# thread (we cannot force-kill a blocked C-level socket read) cannot starve it.
_CALL_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=256, thread_name_prefix="worker-call"
)


@dataclass
class CallRecord:
    """One measured worker call: which model, how many tokens, what it cost."""

    model_id: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    cached: bool = False
    text: str = ""


@dataclass
class CostLedger:
    """Accumulates `CallRecord`s for run-level token/cost reporting.

    A plain list plus a few aggregations — not a database. Append with `add()`,
    then query totals or `report()` for a human-readable summary.
    """

    records: list[CallRecord] = field(default_factory=list)
    # Concurrent rollouts call `add` from many threads; guard the mutation.
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, record: CallRecord) -> None:
        with self._lock:
            self.records.append(record)

    def total_usd(self) -> float:
        return sum(r.cost_usd for r in self.records)

    def total_tokens(self) -> int:
        return sum(r.tokens_in + r.tokens_out for r in self.records)

    def by_model(self) -> dict[str, dict]:
        """Per-model aggregates: calls, tokens_in, tokens_out, cost_usd."""
        out: dict[str, dict] = {}
        for r in self.records:
            agg = out.setdefault(
                r.model_id,
                {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0},
            )
            agg["calls"] += 1
            agg["tokens_in"] += r.tokens_in
            agg["tokens_out"] += r.tokens_out
            agg["cost_usd"] += r.cost_usd
        return out

    def report(self) -> str:
        """Plain-text spend summary, one line per model plus a total."""
        lines = ["model            calls   tok_in  tok_out      cost_usd"]
        for model_id, agg in sorted(self.by_model().items()):
            lines.append(
                f"{model_id:<15} {agg['calls']:>5} {agg['tokens_in']:>8} "
                f"{agg['tokens_out']:>8} {agg['cost_usd']:>13.6f}"
            )
        lines.append(
            f"{'TOTAL':<15} {len(self.records):>5} "
            f"{sum(r.tokens_in for r in self.records):>8} "
            f"{sum(r.tokens_out for r in self.records):>8} "
            f"{self.total_usd():>13.6f}"
        )
        return "\n".join(lines)


_MAX_CONN_RETRIES = int(os.getenv("FUGU_CONN_RETRIES", "4"))


def _is_transient_connection(exc: BaseException) -> bool:
    """True for transient NETWORK errors (not API/model errors) worth retrying.

    A dropped/blippy local connection surfaces as ``openai.APIConnectionError``
    ("Connection error."); retrying the same call after a short backoff recovers
    it instead of scoring the (model, problem) as a permanent failure. HTTP status
    errors (4xx/5xx) are deliberately NOT matched — those are real and propagate
    immediately for the circuit breaker.
    """
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "apiconnection" in name
        or "connectionerror" in name
        or "connection error" in msg
        or "connection reset" in msg
        or "connection aborted" in msg
        or "remote end closed" in msg
        or "temporarily unavailable" in msg
        or "name or service not known" in msg
        or "max retries exceeded" in msg
    )


def call_spec(
    spec: WorkerSpec,
    messages: list,
    *,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    ledger: CostLedger | None = None,
) -> CallRecord:
    """Invoke any `WorkerSpec` on pre-built `messages`; return a measured `CallRecord`.

    The measured core shared by `call_worker` (POOL workers) and non-POOL callers
    — notably the Conductor *planner*, which is not a pool member but must ride the
    identical LangChain path so it is priced and measured the same way. The call
    runs inside `get_usage_metadata_callback()` for the provider's real token
    counts, priced with `pool.call_cost_usd`, and recorded if a `ledger` is given.

    `spec` need NOT be in `POOL`; only its pricing/backend fields are used. The
    blocking `.invoke()` (plus token accounting) runs in a side thread under a hard
    wall-clock cap (`_HARD_CALL_TIMEOUT`): a stuck connection whose own timeout
    never fires is abandoned and raised as `TimeoutError` rather than hanging the
    whole concurrent run. The same OpenRouter key-rotation (402) and transient
    connection-retry apply. `messages` are passed through verbatim — the caller is
    responsible for building them (system/human, `apply_no_think`).
    """
    def _invoke_and_measure(model) -> tuple[int, int, str]:
        with get_usage_metadata_callback() as cb:
            response = model.invoke(messages)
            # `usage_metadata` is keyed by the model's reported name; we issue
            # exactly one call here, so sum across keys to stay robust to naming.
            tokens_in = sum(u.get("input_tokens", 0) for u in cb.usage_metadata.values())
            tokens_out = sum(u.get("output_tokens", 0) for u in cb.usage_metadata.values())

        content = response.content
        if isinstance(content, str):
            text = content
        else:  # some backends return content as a list of parts; join the text.
            text = "".join(
                part if isinstance(part, str) else part.get("text", "")
                for part in content
            )
        return tokens_in, tokens_out, text

    # OpenRouter credits are per-account: a depleted account returns HTTP 402. On
    # that (and ONLY that) we rotate `OR_KEYS` to the next account and retry the
    # SAME call. The loop terminates because `advance()` returns the unchanged key
    # once on the last one (→ re-raise). Non-credit errors and the hard wall-clock
    # timeout propagate unchanged for the circuit breaker to absorb.
    on_openrouter = route_backend(spec) == "openrouter"
    conn_attempts = 0
    while True:
        used_key = OR_KEYS.current() if on_openrouter else None
        model = build_chat_model(spec, max_tokens=max_tokens, temperature=temperature)
        future = _CALL_POOL.submit(_invoke_and_measure, model)
        try:
            tokens_in, tokens_out, text = future.result(timeout=_HARD_CALL_TIMEOUT)
            break
        except concurrent.futures.TimeoutError as exc:
            # Stuck connection whose own timeout never fired: abandon the side
            # thread and surface a normal failure for the circuit breaker.
            raise TimeoutError(
                f"worker {spec.id!r} exceeded {_HARD_CALL_TIMEOUT:.0f}s wall-clock cap"
            ) from exc
        except Exception as exc:
            if (
                on_openrouter
                and used_key is not None
                and looks_like_credit_exhaustion(exc)
                and OR_KEYS.advance(used_key) != used_key
            ):
                continue  # rotated to a fresh account → retry the same call
            if _is_transient_connection(exc) and conn_attempts < _MAX_CONN_RETRIES:
                conn_attempts += 1
                time.sleep(min(8.0, 1.5 * 2 ** (conn_attempts - 1)))  # 1.5,3,6,8s backoff
                continue  # transient network blip → retry the SAME call (connection-proof)
            raise

    record = CallRecord(
        model_id=spec.id,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=call_cost_usd(spec, tokens_in, tokens_out),
        text=text,
    )
    if ledger is not None:
        ledger.add(record)
    return record


def call_worker(
    model_id: str,
    prompt: str,
    *,
    system: str | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    ledger: CostLedger | None = None,
) -> CallRecord:
    """Call a POOL worker by id and return a measured `CallRecord`.

    The measured cousin of `client.worker()`: looks up the `WorkerSpec` in
    `POOL_BY_ID`, builds the system/human messages (applying `apply_no_think`),
    and delegates to `call_spec` for the instrumented, retried, timeout-capped
    invoke. Backwards-compatible signature; behaviour is unchanged.
    """
    spec = POOL_BY_ID.get(model_id)
    if spec is None:
        raise KeyError(f"Unknown worker id {model_id!r}; known: {sorted(POOL_BY_ID)}")

    messages: list = []
    if system:
        messages.append(SystemMessage(content=system))
    messages.append(HumanMessage(content=apply_no_think(spec, prompt)))

    return call_spec(
        spec, messages, max_tokens=max_tokens, temperature=temperature, ledger=ledger
    )


def enable_cache(path: str | None = None) -> None:
    """Turn ON a global LangChain response cache. OFF by default — opt-in only.

    ⚠️ DANGER — deterministic / eval workloads ONLY (temperature == 0).
    The cache is keyed on (prompt, params), so a cache HIT returns the SAME
    completion every time. For GRPO rollouts (64 samples per prompt at
    temperature 1.0) that would return one identical completion repeatedly and
    SILENTLY destroy rollout diversity, breaking training. NEVER call this on a
    code path that does sampling. Use it only to avoid paying twice for
    re-running deterministic prompts (e.g. an eval pass you re-execute).

    `set_llm_cache` is a *process-global* switch: enabling it here affects every
    LangChain model in the process until `disable_cache()` is called.

    With `path` given, use a persistent on-disk SQLite cache (requires
    langchain_community); otherwise an in-process `InMemoryCache`.
    """
    if path is None:
        set_llm_cache(InMemoryCache())
        return
    if not _HAS_SQLITE_CACHE:
        raise RuntimeError(
            "Persistent cache needs langchain_community (pip install langchain-community); "
            "call enable_cache() with no path for an in-memory cache instead."
        )
    set_llm_cache(SQLiteCache(database_path=path))


def disable_cache() -> None:
    """Turn the global response cache back OFF (the default state)."""
    set_llm_cache(None)
