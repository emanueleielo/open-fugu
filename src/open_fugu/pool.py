"""The worker pool — the diverse set of LLMs the coordinator routes over.

Each worker can be reached either via a direct provider key OR via OpenRouter
(which proxies Anthropic/OpenAI/Google too). The worker layer (workers/) picks
the backend at runtime based on which keys are present in .env.

Prices are USD per 1M tokens (input, output), used for $ spend reporting.
Pool selected 2026-06-28 via greedy marginal oracle on probe results (reliable_curve
saturated at step 4 — see _internal/PLAN.md §4.2).
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel


class Tier(str, Enum):
    FRONTIER = "frontier"  # premium closed (your direct keys, or via OpenRouter)
    CHEAP = "cheap"        # strong-but-cheap (GLM)
    OPEN = "open"          # self-hostable open weights, served via OpenRouter


class WorkerSpec(BaseModel):
    id: str                      # short stable id used in plans/datasets
    tier: Tier
    direct_provider: str | None  # "anthropic" | "openai" | "google" | None
    direct_model: str | None     # model string for the direct provider
    openrouter_model: str        # model string on OpenRouter (always available)
    price_in: float              # $/1M input tokens
    price_out: float             # $/1M output tokens
    reasoning: bool = False      # request extended/thinking mode
    or_provider: str | None = None  # pin a fast OpenRouter provider (e.g. "Groq") — avoids slow auto-routing
    no_think: bool = False       # append "/no_think" (Qwen3 non-reasoning slots: disables default thinking)
    note: str = ""


# 4-model pool — selected empirically by greedy marginal oracle (probe 2026-06-28).
# All via OpenRouter (or_provider=None → auto-route with fallbacks). No direct
# provider accounts needed. Diverse by family and size; reliable_curve saturated at 4.
POOL: list[WorkerSpec] = [
    WorkerSpec(id="gpt-oss-20b",  tier=Tier.OPEN, direct_provider=None, direct_model=None,
               openrouter_model="openai/gpt-oss-20b", price_in=0.03, price_out=0.14,
               note="OpenAI GPT-OSS 20B (acc=0.704, best single model in probe)"),
    WorkerSpec(id="mistral-24b",  tier=Tier.OPEN, direct_provider=None, direct_model=None,
               openrouter_model="mistralai/mistral-small-24b-instruct-2501", price_in=0.05, price_out=0.08,
               note="Mistral Small 24B Instruct 2501 (acc=0.481, diverse family)"),
    WorkerSpec(id="llama-70b",    tier=Tier.OPEN, direct_provider=None, direct_model=None,
               openrouter_model="meta-llama/llama-3.3-70b-instruct", price_in=0.10, price_out=0.32,
               note="Llama 3.3 70B Instruct (acc=0.537, large open weights)"),
    WorkerSpec(id="gpt-oss-120b", tier=Tier.OPEN, direct_provider=None, direct_model=None,
               openrouter_model="openai/gpt-oss-120b", price_in=0.03, price_out=0.15,
               note="OpenAI GPT-OSS 120B (acc=0.630, high-capacity slot)"),
]

POOL_BY_ID: dict[str, WorkerSpec] = {w.id: w for w in POOL}


# Worker output budget by problem domain — verified 2026-06-24 against real data
# (bigcodebench canonical solutions: p90 181 / max 257 tokens body + header +
# explanation; math worker solutions observed 400-800 tokens). Sized to avoid
# truncating a correct answer (which would pollute the training/eval signal).
MAX_TOKENS_BY_DOMAIN: dict[str, int] = {
    "code": 2048,      # full programs (LiveCodeBench/BigCodeBench)
    "math": 1024,      # short gold answer, but the worker shows its working
    "knowledge": 512,  # MCQ: a letter + a brief justification
}
_DEFAULT_MAX_TOKENS = 1024


def max_tokens_for(domain: str) -> int:
    """Worker output cap for a problem domain (avoids truncating correct answers)."""
    return MAX_TOKENS_BY_DOMAIN.get(domain, _DEFAULT_MAX_TOKENS)


def call_cost_usd(spec: WorkerSpec, tokens_in: int, tokens_out: int) -> float:
    """USD cost of a single worker call — for $ spend tracking/reporting."""
    return tokens_in * spec.price_in / 1e6 + tokens_out * spec.price_out / 1e6
