"""Single worker interface — call any pool worker through one function.

OpenRouter is the always-available backend (it proxies Anthropic/OpenAI/Google),
so `worker()` works end-to-end with only an OPENROUTER_API_KEY. When a worker has
a direct provider AND its key + LangChain package are present, we route directly
instead (slightly cheaper / closer to the provider); otherwise we use OpenRouter.

Backend choice is resolved per worker by `route_backend()`, which is pure and
network-free so it can be unit-tested without spending budget.
"""
from __future__ import annotations

import importlib.util

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI

from open_fugu.config import get_settings
from open_fugu.pool import POOL_BY_ID, WorkerSpec
from open_fugu.workers.keyring import KeyRing

# Process-global OpenRouter key ring (primary first). `call_worker` rotates it on
# a credit-exhaustion (402) so a long run rolls onto the next account instead of
# aborting; `build_chat_model` always reads the current active key.
OR_KEYS = KeyRing(get_settings().openrouter_api_keys)

# Shared client-side rate limiter so we never hammer a provider into 429s. It
# throttles request RATE only (not token budget); when the bucket is empty the
# wait happens *inside* the model call. One shared limiter is plenty for the POC.
# `requests_per_second` is the steady-state cap; `max_bucket_size` the burst.
_RATE_LIMITER = InMemoryRateLimiter(
    requests_per_second=5.0,
    check_every_n_seconds=0.1,
    max_bucket_size=5.0,
)

# Per-request timeout (s) and retries. Without a timeout a single hung API call
# blocks a worker thread forever and stalls the whole concurrent training run; a
# timeout turns it into a normal failure (caught by the circuit breaker).
_REQUEST_TIMEOUT = 90.0
_MAX_RETRIES = 2

# `init_chat_model` lives in the `langchain` meta-package, which is optional here.
# Detect it (and the per-provider packages) at import time so the direct path is
# fully guarded — the module must import and OpenRouter must work without them.
_HAS_INIT_CHAT_MODEL = importlib.util.find_spec("langchain") is not None

if _HAS_INIT_CHAT_MODEL:
    from langchain.chat_models import init_chat_model
else:  # pragma: no cover - exercised only when `langchain` is absent
    init_chat_model = None  # type: ignore[assignment]

# Map our pool's provider names to LangChain `model_provider` ids and the
# package that must be installed for that provider's chat model to load.
_DIRECT_PROVIDERS: dict[str, tuple[str, str]] = {
    "anthropic": ("anthropic", "langchain_anthropic"),
    "openai": ("openai", "langchain_openai"),
    "google": ("google_genai", "langchain_google_genai"),
}

# Per-provider settings attribute holding the direct API key.
_DIRECT_KEY_ATTR: dict[str, str] = {
    "anthropic": "anthropic_api_key",
    "openai": "openai_api_key",
    "google": "google_api_key",
}


def _direct_available(spec: WorkerSpec) -> bool:
    """True iff this worker can be reached via its direct provider right now."""
    if not _HAS_INIT_CHAT_MODEL or spec.direct_provider is None:
        return False
    if spec.direct_provider not in _DIRECT_PROVIDERS:
        return False
    _, package = _DIRECT_PROVIDERS[spec.direct_provider]
    if importlib.util.find_spec(package) is None:
        return False
    key = getattr(get_settings(), _DIRECT_KEY_ATTR[spec.direct_provider], None)
    return bool(key)


def route_backend(spec: WorkerSpec) -> str:
    """Pick the backend for a worker: "direct" or "openrouter".

    Direct only when the provider key AND its LangChain package are present;
    otherwise OpenRouter (always available). Pure / network-free for testing.
    """
    return "direct" if _direct_available(spec) else "openrouter"


def build_chat_model(
    spec: WorkerSpec,
    *,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    timeout: float = _REQUEST_TIMEOUT,
    max_retries: int = _MAX_RETRIES,
) -> BaseChatModel:
    """Build the LangChain chat model for a worker, routed to the best backend.

    For `spec.reasoning` workers we request reasoning/thinking mode. OpenRouter
    exposes this uniformly via `reasoning={"enabled": True}`; on the direct path
    it is passed through to the provider (Anthropic/Gemini honour it, OpenAI
    ignores an unknown kwarg) — direct reasoning toggles are model-specific, so
    OpenRouter remains the reliable way to get reasoning mode.
    """
    if route_backend(spec) == "direct":
        provider, _ = _DIRECT_PROVIDERS[spec.direct_provider]  # type: ignore[index]
        key = getattr(get_settings(), _DIRECT_KEY_ATTR[spec.direct_provider])  # type: ignore[index]
        kwargs: dict = {
            "model_provider": provider,
            "api_key": key,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "timeout": timeout,
            "max_retries": max_retries,
            "rate_limiter": _RATE_LIMITER,
        }
        if spec.reasoning:
            kwargs["reasoning"] = {"enabled": True}
        return init_chat_model(spec.direct_model, **kwargs)

    settings = get_settings()
    # OpenRouter via ChatOpenAI's base_url — NOT the langchain-openrouter
    # ChatOpenRouter wrapper, which ignores `timeout` and has its own retry/backoff
    # that hangs for minutes on a slow/429 provider. ChatOpenAI honours the real
    # request timeout (so a stuck call fails fast → circuit breaker) and reports
    # usage_metadata for cost tracking.
    #
    # extra_body merges OpenRouter-specific fields into the request body:
    #  - provider: try the fast pinned provider FIRST, but allow_fallbacks=True so a
    #    429/error falls back to another provider for the SAME model instead of
    #    hard-failing the rollout (observed: deepseek-v3.2 via Baidu 429s under 64-wide
    #    load, which scored 0 and corrupted the fitness signal). Fallback is slower but
    #    succeeds, which matters far more than latency for a training run.
    #  - reasoning: enable thinking for reasoning workers.
    extra_body: dict = {}
    if spec.or_provider:
        extra_body["provider"] = {"order": [spec.or_provider], "allow_fallbacks": True}
    else:
        # No pinned provider → ask OpenRouter for the FASTEST provider (highest
        # throughput) for this model, with fallback. Without this, OpenRouter's
        # default routing can land on a slow provider, which both hurts latency
        # and makes a model look "slow" when a faster provider exists. Sorting by
        # throughput means a model is only judged slow if even its BEST provider is.
        extra_body["provider"] = {"sort": "throughput", "allow_fallbacks": True}
    if spec.reasoning:
        extra_body["reasoning"] = {"enabled": True}
    api_key = OR_KEYS.current() or settings.openrouter_api_key
    if not api_key:
        # Fail loudly: with api_key=None, ChatOpenAI silently falls back to the
        # OPENAI_API_KEY env var and would send the user's OpenAI key to openrouter.ai.
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set (looked in the environment and .env); "
            "it is required to reach the worker pool. Set it, or use FUGU_MOCK=1 / "
            "--mock for the offline demo."
        )
    return ChatOpenAI(
        model=spec.openrouter_model,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
        extra_body=extra_body or None,
        rate_limiter=_RATE_LIMITER,
    )


def apply_no_think(spec: WorkerSpec, prompt: str) -> str:
    """Append Qwen3's ``/no_think`` directive for non-reasoning Qwen slots.

    Qwen3 models 'think' by default, which fills the token budget with reasoning
    and can return empty content for short answers; ``/no_think`` disables it.
    No-op for workers without ``no_think`` set.
    """
    return f"{prompt} /no_think" if spec.no_think else prompt


def worker(
    model_id: str,
    prompt: str,
    *,
    system: str | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.2,
) -> str:
    """Call a pool worker by id and return its text response.

    Looks up the `WorkerSpec` in `POOL_BY_ID`, builds the routed chat model, and
    invokes it with `prompt` (and optional `system` message).
    """
    spec = POOL_BY_ID.get(model_id)
    if spec is None:
        raise KeyError(f"Unknown worker id {model_id!r}; known: {sorted(POOL_BY_ID)}")

    model = build_chat_model(spec, max_tokens=max_tokens, temperature=temperature)

    messages: list = []
    if system:
        messages.append(SystemMessage(content=system))
    messages.append(HumanMessage(content=apply_no_think(spec, prompt)))

    response = model.invoke(messages)
    content = response.content
    if isinstance(content, str):
        return content
    # Some backends return content as a list of parts; join the text pieces.
    return "".join(
        part if isinstance(part, str) else part.get("text", "")
        for part in content
    )
