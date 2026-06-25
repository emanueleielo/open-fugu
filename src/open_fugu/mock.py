"""Offline mock mode — deterministic seams so the coordinators run with zero keys.

Both coordinators take injectable ``decide_fn`` / ``worker_fn`` / ``conductor_fn``
seams (that is *why* they exist). This module supplies deterministic, clearly
labelled mock implementations of those seams plus two convenience runners, so the
CLI ``--demo`` / ``--self-test``, the ``examples/``, and a network-free CI can
exercise the full LangGraph graphs with **zero API keys and zero spend**.

``FUGU_MOCK=1`` (read by :func:`is_mock`) is the switch the CLI/serve consult to
decide whether to wire these seams instead of the real (network) defaults.

The mock outputs are honestly labelled ``[mock …]`` — they reproduce the control
FLOW (a solver answers, a verifier ACCEPTs and stops the TRINITY loop; the
Conductor emits a 2-step plan whose second step reads the first), never pretend
to be real model intelligence.
"""
from __future__ import annotations

import os

from open_fugu.scaffold.conductor import run_conductor
from open_fugu.scaffold.plan import Plan, Step
from open_fugu.scaffold.trinity_loop import run_trinity

_TRUTHY = {"1", "true", "yes", "on"}


def is_mock() -> bool:
    """True iff ``FUGU_MOCK`` is set to a truthy value (``1``/``true``/``yes``/``on``)."""
    return os.getenv("FUGU_MOCK", "").strip().lower() in _TRUTHY


# ---------------------------------------------------------------------------
# TRINITY mock seams
# ---------------------------------------------------------------------------

def mock_decide_fn(observation: str) -> tuple[int, str]:
    """Deterministic router: solve first, then verify (so the loop terminates).

    Reads the loop's own state from the observation ``O_k``: before any solver
    has run, ``O_k`` is just the query, so we route to a **worker**; once a solver
    answer has folded a ``<reference_thought_N>`` into ``O_k`` we route to a
    **verifier**, which ACCEPTs and ends the run. No turn counter needed — this is
    coherent with the real loop mechanics.
    """
    if "<reference_thought_" in observation:
        return 0, "verifier"
    return 0, "worker"


def mock_trinity_worker_fn(model_index: int, role: str, prompt: str) -> str:
    """Deterministic per-role output for the TRINITY loop (clearly mock-labelled)."""
    if role == "verifier":
        return "ACCEPT — the response is correct and complete. (mock verifier)"
    if role == "thinker":
        return (
            "<suggestion>State the final answer explicitly.</suggestion>\n"
            "<suggested_role>verifier</suggested_role>"
        )
    # worker / solver: a <think> block (folded into O_k) + a final answer.
    return (
        "<think>Mock reasoning — offline mock worker, no real model was called."
        "</think>\n"
        f"[mock answer from model {model_index}]"
    )


# ---------------------------------------------------------------------------
# Conductor mock seams
# ---------------------------------------------------------------------------

def mock_conductor_fn(problem: str) -> Plan:
    """A fixed 2-step plan: step 1 analyzes, step 2 answers using step 1's output."""
    return Plan(
        steps=(
            Step(subtask="Analyze the problem and outline an approach.", model=0, access=()),
            Step(subtask="Produce the final answer using the analysis.", model=1, access=(0,)),
        )
    )


def mock_conductor_worker_fn(model_index: int, prompt: str) -> str:
    """Deterministic worker output for the Conductor executor (clearly mock-labelled)."""
    return f"[mock output from model {model_index}]"


# ---------------------------------------------------------------------------
# Convenience runners — wire the mock seams into the real graphs
# ---------------------------------------------------------------------------

def run_trinity_offline(problem: str, *, max_turns: int = 5, **kwargs) -> str:
    """Run the real TRINITY LangGraph loop with mock seams — zero network."""
    return run_trinity(
        problem,
        mock_decide_fn,
        worker_fn=mock_trinity_worker_fn,
        max_turns=max_turns,
        **kwargs,
    )


def run_conductor_offline(problem: str, **kwargs) -> str:
    """Run the real Conductor LangGraph workflow with mock seams — zero network."""
    return run_conductor(
        problem,
        conductor_fn=mock_conductor_fn,
        worker_fn=mock_conductor_worker_fn,
        **kwargs,
    )
