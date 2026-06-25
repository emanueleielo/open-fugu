"""Resolve a coordinator + problem into a final answer — the shared runtime behind
both the `fugu` CLI and the serve endpoint.

One function, :func:`run_coordinator`, hides the three honest run modes:

* **mock** (``FUGU_MOCK=1``) — the deterministic offline seams; zero keys/spend.
* **conductor** — the real prompted planner; needs only an API key (no torch).
* **trinity** — the real trained 0.6B head; needs the ``[train]`` extra (torch +
  transformers) AND a trained checkpoint (``FUGU_TRINITY_CKPT`` / ``FUGU_CKPT``).

TRINITY's head pulls in torch, which is NOT a core dependency, so its import is
guarded at module top with ``importlib.util.find_spec`` — the same idiom used in
``workers/client.py``/``cost.py``. This keeps the module importable (for the mock
and Conductor paths) on a core-only install; the TRINITY path raises a clear,
actionable error when torch or a checkpoint is absent.
"""
from __future__ import annotations

import importlib.util
import os

from open_fugu.mock import is_mock, run_conductor_offline, run_trinity_offline
from open_fugu.scaffold.conductor import run_conductor
from open_fugu.scaffold.trinity_loop import run_trinity
from open_fugu.workers.cost import CostLedger

# torch (the [train] extra) backs TRINITY's trained head. Guard the import so the
# mock + Conductor paths work on a core-only install.
_HAS_TORCH = importlib.util.find_spec("torch") is not None
if _HAS_TORCH:
    import numpy as np

    from open_fugu.scaffold.trinity_head import TrinityCoordinator
else:  # pragma: no cover - exercised only on a core-only (no-torch) install
    np = None  # type: ignore[assignment]
    TrinityCoordinator = None  # type: ignore[assignment]

COORDINATORS: tuple[str, str] = ("trinity", "conductor")
# Default coordinator for the CLI/serve when none is named. TRINITY is the paper's
# headline coordinator; override with FUGU_COORDINATOR=conductor.
DEFAULT_COORDINATOR = os.getenv("FUGU_COORDINATOR", "trinity")

# Cache loaded TRINITY coordinators by checkpoint path — serve loads the model
# once and reuses it across requests rather than re-reading the checkpoint.
_coord_cache: dict[str, "TrinityCoordinator"] = {}


def _load_trinity_decide():
    """Load the trained TRINITY head and return its ``decide`` callable.

    Raises a clear, actionable RuntimeError when torch (the ``[train]`` extra) or a
    checkpoint is missing — pointing at ``FUGU_MOCK=1`` or the Conductor path.
    """
    if not _HAS_TORCH:
        raise RuntimeError(
            "TRINITY needs the [train] extra (torch + transformers). Install it with "
            "`pip install -e '.[train]'`, OR set FUGU_MOCK=1 for the offline demo, OR "
            "use the Conductor coordinator (FUGU_COORDINATOR=conductor — only needs an API key)."
        )
    ckpt = os.getenv("FUGU_TRINITY_CKPT") or os.getenv("FUGU_CKPT")
    if not ckpt:
        raise RuntimeError(
            "Set FUGU_TRINITY_CKPT to a trained TRINITY checkpoint (.npy) to route with the "
            "real coordinator, OR set FUGU_MOCK=1 for the offline demo."
        )
    if ckpt not in _coord_cache:
        coord = TrinityCoordinator(device=os.getenv("FUGU_DEVICE", "cpu"))
        coord.set_params(np.load(ckpt))
        _coord_cache[ckpt] = coord
    return _coord_cache[ckpt].decide


def run_coordinator(
    problem: str,
    *,
    coordinator: str | None = None,
    ledger: CostLedger | None = None,
    max_turns: int = 5,
    mock: bool = False,
) -> str:
    """Run one coordinator on ``problem`` and return the final answer string.

    ``coordinator`` is ``"trinity"`` | ``"conductor"`` (default
    :data:`DEFAULT_COORDINATOR`). The offline mock seams are used when ``mock`` is
    True OR ``FUGU_MOCK=1`` (zero keys/spend) — ``mock`` lets a caller (the CLI's
    ``--demo``/``--self-test``) force offline without mutating global env.
    ``ledger`` accumulates real worker spend (empty in mock mode — the mock seams
    bypass the network).
    """
    name = (coordinator or DEFAULT_COORDINATOR).lower()
    if name not in COORDINATORS:
        raise ValueError(f"unknown coordinator {name!r}; choose from {COORDINATORS}")

    if mock or is_mock():
        if name == "conductor":
            return run_conductor_offline(problem, ledger=ledger)
        return run_trinity_offline(problem, max_turns=max_turns, ledger=ledger)

    if name == "conductor":
        return run_conductor(problem, ledger=ledger)
    return run_trinity(problem, _load_trinity_decide(), ledger=ledger, max_turns=max_turns)
