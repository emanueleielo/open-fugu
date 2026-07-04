"""OpenRouter API-key rotation with credit-exhaustion failover.

OpenRouter credits are per-account; a depleted account returns HTTP 402. We hold
an ORDERED list of keys (primary first) and, on a 402, advance to the next key so
a long run rolls onto a fresh account instead of aborting. Rotation is
process-global and thread-safe — the many concurrent worker threads share one
active key, and a single advance moves everyone forward together.

Detection is intentionally NARROW: only a true credit/quota 402 rotates keys.
Rate limits (429), bad requests, and provider errors are left to the existing
retry/fallback + circuit-breaker machinery — rotating on a transient blip would
needlessly burn through every account.
"""
from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)

# Substrings (lower-cased) that mark an OpenRouter credit/quota exhaustion. The
# canonical 402 body reads e.g. "This request requires more credits, or fewer
# max_tokens…" or "Insufficient credits". Kept separate from rate-limit (429)
# wording on purpose — see module docstring.
_CREDIT_MARKERS: tuple[str, ...] = (
    "insufficient credit",
    "more credits",
    "negative credit",
    "out of credits",
    "add credits",
    "quota",
)


class KeyRing:
    """Thread-safe ordered API keys with advance-past-exhausted semantics."""

    def __init__(self, keys: list[str]) -> None:
        # Preserve order; drop blanks and duplicates (so value-equality of keys is
        # enough for callers to detect whether an advance actually happened).
        seen: set[str] = set()
        self._keys: list[str] = []
        for k in keys:
            if k and k not in seen:
                seen.add(k)
                self._keys.append(k)
        self._i = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._keys)

    def current(self) -> str | None:
        """The active key, or None if no keys are configured."""
        with self._lock:
            return self._keys[self._i] if self._keys else None

    def advance(self, exhausted_key: str) -> str | None:
        """Advance past ``exhausted_key`` and return the new active key (or None).

        Idempotent under concurrency: only advances when ``exhausted_key`` is
        still the active one, so N threads all failing on the same key advance
        EXACTLY once — we never skip a fresh key just because many calls 402'd
        together. Returns the SAME key when already on the last one, so a caller
        detects "no more keys" via ``ring.advance(k) == k``.
        """
        with self._lock:
            if not self._keys:
                return None
            if self._keys[self._i] == exhausted_key and self._i + 1 < len(self._keys):
                self._i += 1
                logger.warning(
                    "[keyring] OpenRouter key #%d exhausted (402) — rotating "
                    "to key #%d/%d",
                    self._i, self._i + 1, len(self._keys),
                )
            return self._keys[self._i]


def looks_like_credit_exhaustion(exc: BaseException) -> bool:
    """True for an OpenRouter credit/quota 402 — NOT a 429 rate limit.

    Checks the HTTP status first (402), then falls back to substring markers on
    the message for SDKs that don't surface a clean status code.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 402:
        return True
    if status is not None:
        # A clean non-402 status (e.g. a 429 "rate limit quota exceeded") is never
        # credit exhaustion, whatever its message says.
        return False
    msg = str(exc).lower()
    if "402" in msg and "credit" in msg:
        return True
    return any(marker in msg for marker in _CREDIT_MARKERS)
