"""The worker pool — the diverse set of LLMs the coordinator routes over.

Each worker can be reached either via a direct provider key OR via OpenRouter
(which proxies Anthropic/OpenAI/Google too). The worker layer (workers/) picks
the backend at runtime based on which keys are present in .env.

Prices are USD per 1M tokens (input, output), used by the cost-aware reward.
Model ids verified 2026-06-23 against OpenRouter/provider APIs (see _internal/PLAN.md §4.1).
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


# 8-model pool — all SMALL, RECENT, CHEAP open models via OpenRouter. No direct
# provider accounts (Anthropic/OpenAI) → no per-account ban/abuse-flag risk; the whole
# pure-accuracy POC runs in a few $. Diverse by family (DeepSeek/Qwen/Mistral/NVIDIA/
# InclusionAI/Google/IBM) and size (4B → 30B-MoE) so the coordinator has a MEANINGFUL
# routing choice (easy task → small/cheap, hard task → bigger). or_provider=None →
# OpenRouter auto-routes with fallbacks. All validated 2026-06-25: reliable, fast, concise.
POOL: list[WorkerSpec] = [
    WorkerSpec(id="deepseek",    tier=Tier.OPEN, direct_provider=None, direct_model=None,
               openrouter_model="deepseek/deepseek-v4-flash", price_in=0.09, price_out=0.18,
               note="DeepSeek V4 Flash (new, 1M ctx; ~2.5s, concise)"),
    WorkerSpec(id="qwen",        tier=Tier.OPEN, direct_provider=None, direct_model=None,
               openrouter_model="qwen/qwen3-30b-a3b-instruct-2507", price_in=0.048, price_out=0.193,
               note="Qwen3-30B-A3B instruct (MoE ~3B active; new, ~2.7s, non-thinking variant)"),
    WorkerSpec(id="mistral",     tier=Tier.OPEN, direct_provider=None, direct_model=None,
               openrouter_model="mistralai/mistral-small-3.2-24b-instruct", price_in=0.075, price_out=0.20,
               note="Mistral Small 3.2 24B (capable, ~4s)"),
    WorkerSpec(id="nemotron",    tier=Tier.OPEN, direct_provider=None, direct_model=None,
               openrouter_model="nvidia/nemotron-3-nano-30b-a3b", price_in=0.05, price_out=0.20,
               note="NVIDIA Nemotron 3 Nano 30B-A3B (MoE, new, ~2.8s)"),
    WorkerSpec(id="ling",        tier=Tier.OPEN, direct_provider=None, direct_model=None,
               openrouter_model="inclusionai/ling-2.6-flash", price_in=0.01, price_out=0.03,
               note="InclusionAI Ling 2.6 Flash (ultra-cheap, ~1.3s)"),
    WorkerSpec(id="gemma-large", tier=Tier.OPEN, direct_provider=None, direct_model=None,
               openrouter_model="google/gemma-3-12b-it", price_in=0.05, price_out=0.15,
               note="Gemma 3 12B (~3s)"),
    WorkerSpec(id="gemma-small", tier=Tier.OPEN, direct_provider=None, direct_model=None,
               openrouter_model="google/gemma-3-4b-it", price_in=0.05, price_out=0.10,
               note="Gemma 3 4B (small/cheap target for easy tasks → size diversity)"),
    WorkerSpec(id="granite",     tier=Tier.OPEN, direct_provider=None, direct_model=None,
               openrouter_model="ibm-granite/granite-4.1-8b", price_in=0.05, price_out=0.10,
               note="IBM Granite 4.1 8B (new, ~1.3s)"),
]

POOL_BY_ID: dict[str, WorkerSpec] = {w.id: w for w in POOL}


# Worker output budget by problem domain — verified 2026-06-24 against real data
# (bigcodebench canonical solutions: p90 181 / max 257 tokens body + header +
# explanation; math worker solutions observed 400-800 tokens). Sized to avoid
# truncating a correct answer (which would pollute the training/eval signal).
MAX_TOKENS_BY_DOMAIN: dict[str, int] = {
    "code": 2048,       # full programs (LiveCodeBench/BigCodeBench)
    "math": 1024,       # short gold answer, but the worker shows its working
    "reasoning": 1024,  # free-form (RLPR)
    "knowledge": 512,   # MCQ: a letter + a brief justification
}
_DEFAULT_MAX_TOKENS = 1024


def max_tokens_for(domain: str) -> int:
    """Worker output cap for a problem domain (avoids truncating correct answers)."""
    return MAX_TOKENS_BY_DOMAIN.get(domain, _DEFAULT_MAX_TOKENS)


def call_cost_usd(spec: WorkerSpec, tokens_in: int, tokens_out: int) -> float:
    """USD cost of a single worker call — feeds the cost-aware reward."""
    return tokens_in * spec.price_in / 1e6 + tokens_out * spec.price_out / 1e6
