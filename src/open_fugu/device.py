"""Device selection so the same code runs locally or on RunPod, unchanged.

Auto-detects the best available torch device: CUDA (RunPod GPU) > MPS (Apple
Silicon) > CPU. Override with the env var ``FUGU_DEVICE=cuda|mps|cpu``.

This module imports torch, so it is only used by the model/training code
(TRINITY + Conductor). The rest of the package (data, workers, eval, Conductor
scaffold) stays torch-free and importable without the [train] extra.
"""
from __future__ import annotations

import os

import torch

_VALID = {"cuda", "mps", "cpu"}


def get_device(prefer: str | None = None) -> torch.device:
    """Return the torch device to use.

    Order: explicit ``prefer`` arg, then ``FUGU_DEVICE`` env, then auto-detect
    CUDA > MPS > CPU. An unavailable explicit choice still wins (so a misconfig
    fails loudly at use-time rather than silently running on the wrong device).
    """
    choice = (prefer or os.getenv("FUGU_DEVICE") or "").lower()
    if choice in _VALID:
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_info() -> str:
    """Human-readable description of the selected device (for logs)."""
    dev = get_device()
    if dev.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return dev.type
