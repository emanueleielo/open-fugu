"""Central configuration: load provider keys from .env and expose typed settings.

Secrets live ONLY in .env (gitignored). Never hardcode keys.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

# Repo root = two levels up from src/open_fugu/config.py
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"
load_dotenv(ENV_PATH)


def _openrouter_keys() -> list[str]:
    """Ordered OpenRouter keys (primary first) for credit-exhaustion failover.

    Sources, in order: ``OPENROUTER_API_KEY`` (which may itself hold several keys
    separated by commas/whitespace), then ``OPENROUTER_API_KEY_2``, ``_3``, …
    (sequentially numbered; the scan stops at the first gap). Blanks and
    duplicates are dropped, order preserved.
    """
    raw: list[str] = re.split(r"[,\s]+", os.getenv("OPENROUTER_API_KEY", "").strip())
    i = 2
    while (extra := os.getenv(f"OPENROUTER_API_KEY_{i}")):
        raw += re.split(r"[,\s]+", extra.strip())
        i += 1
    seen: set[str] = set()
    return [k for k in raw if k and not (k in seen or seen.add(k))]


class Settings(BaseModel):
    """Runtime settings sourced from environment variables."""

    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    google_api_key: str | None = None
    openrouter_api_key: str | None = None       # first key (back-compat)
    openrouter_api_keys: list[str] = []          # ordered, primary first (failover)
    hf_token: str | None = None
    wandb_api_key: str | None = None

    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    @property
    def has_openrouter(self) -> bool:
        return bool(self.openrouter_api_key)

    def require(self, *names: str) -> None:
        """Raise if any named key is missing (call before spending budget)."""
        missing = [n for n in names if not getattr(self, n)]
        if missing:
            raise RuntimeError(
                f"Missing required keys in {ENV_PATH}: {', '.join(missing)}"
            )


@lru_cache
def get_settings() -> Settings:
    or_keys = _openrouter_keys()
    return Settings(
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        openrouter_api_key=(or_keys[0] if or_keys else None),
        openrouter_api_keys=or_keys,
        hf_token=os.getenv("HF_TOKEN"),
        wandb_api_key=os.getenv("WANDB_API_KEY"),
    )
