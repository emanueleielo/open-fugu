"""Run the Conductor as a LangGraph workflow with a real (prompted) planner.

The Conductor reads a problem, emits an agentic workflow (subtasks + model
assignments + a selective access graph), and that plan is executed by the
recursive engine in ``executor.py``. This module supplies the *planner* half:

* build the Conductor prompt (``prompts.build_conductor_prompt``),
* invoke a planner model through LangChain (``workers.cost.call_spec`` — the
  SAME measured path a worker uses, so the planner is priced + measured too),
* parse the reply into a typed ``Plan`` (``plan.parse_plan``).

``run_conductor`` is the public entry, mirroring ``run_trinity``: one call,
returns a ``str``, accepts a ``CostLedger``, exposes injectable ``conductor_fn``
/ ``worker_fn`` seams so the whole graph is unit-testable with zero network.

**Honest caveat.** This planner is *prompted*, not the paper's GRPO-trained 7B
coordinator. It reproduces the Conductor MECHANISM (decompose → assign → route
selective context → bounded recursion), NOT the paper's trained-model numbers.
GRPO training is explicitly out of scope here.

The planner model is ``FUGU_CONDUCTOR_MODEL`` (default below), reached through
the same OpenRouter/LangChain stack as the pool.
"""
from __future__ import annotations

import os

from langchain_core.messages import HumanMessage, SystemMessage

from open_fugu.pool import POOL, Tier, WorkerSpec
from open_fugu.scaffold.executor import ConductorFn, WorkerFn, run_workflow
from open_fugu.scaffold.plan import Plan, parse_plan
from open_fugu.scaffold.prompts import build_conductor_prompt
from open_fugu.workers.cost import CostLedger, call_spec

# The planner model on OpenRouter. The Conductor paper trains a ~7B coordinator
# with GRPO; here we PROMPT a capable instruct model to emit the same plan format
# (mechanism repro, not trained-model numbers). Override via FUGU_CONDUCTOR_MODEL.
_DEFAULT_CONDUCTOR_MODEL = "openai/gpt-oss-120b"  # [INFER] capable + cheap, in our validated set

# Pricing for the planner's $ accounting. Tracks the DEFAULT model's OpenRouter
# price; overriding FUGU_CONDUCTOR_MODEL with a differently-priced model makes the
# planner's $ figure approximate (token COUNTS stay exact regardless).
_CONDUCTOR_PRICE_IN = 0.03   # $/1M input tokens  [DATA] gpt-oss-120b on OpenRouter
_CONDUCTOR_PRICE_OUT = 0.15  # $/1M output tokens [DATA] gpt-oss-120b on OpenRouter


def conductor_spec(model: str | None = None) -> WorkerSpec:
    """The planner as a ``WorkerSpec`` so it rides the exact worker LangChain path.

    Deliberately NOT a member of ``POOL`` — workers are indexed ``0..n-1`` and the
    planner is a separate role. Resolution order for the model string:
    explicit ``model`` arg → ``FUGU_CONDUCTOR_MODEL`` env → ``_DEFAULT_CONDUCTOR_MODEL``.
    """
    or_model = model or os.getenv("FUGU_CONDUCTOR_MODEL", _DEFAULT_CONDUCTOR_MODEL)
    return WorkerSpec(
        id="conductor",
        tier=Tier.OPEN,
        direct_provider=None,
        direct_model=None,
        openrouter_model=or_model,
        price_in=_CONDUCTOR_PRICE_IN,
        price_out=_CONDUCTOR_PRICE_OUT,
        note="Conductor planner (prompted; emits the agentic-workflow plan)",
    )


def plan_problem(
    problem: str,
    *,
    n_models: int = len(POOL),
    max_steps: int = 5,
    allow_recursion: bool = True,
    model: str | None = None,
    ledger: CostLedger | None = None,
) -> Plan | None:
    """Ask the planner for a ``Plan`` for ``problem`` (``None`` if no valid plan).

    Builds the Conductor prompt, invokes the planner via ``call_spec`` (measured +
    priced + keyring/timeout, identical to a worker call), and parses the reply
    with ``parse_plan`` bounded to ``n_models`` so the recurse sentinel
    (``model_id == n_models``) is accepted. A malformed reply parses to ``None`` —
    ``run_workflow`` treats that as ``FAILURE`` (``""``), never a crash.
    """
    system, user = build_conductor_prompt(problem, n_models, max_steps, allow_recursion)
    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    record = call_spec(conductor_spec(model), messages, ledger=ledger)
    return parse_plan(record.text, n_models=n_models)


def default_conductor_fn(
    *,
    n_models: int = len(POOL),
    max_steps: int = 5,
    allow_recursion: bool = True,
    model: str | None = None,
    ledger: CostLedger | None = None,
) -> ConductorFn:
    """A ``ConductorFn`` (``problem -> Plan | None``) backed by the real planner.

    The bound config is reused on every call — including the recursive sub-plan
    calls ``executor`` makes when a step delegates back to the Conductor — so
    recursion plans with the same settings and shares the same ledger.
    """

    def conductor_fn(problem: str) -> Plan | None:
        return plan_problem(
            problem,
            n_models=n_models,
            max_steps=max_steps,
            allow_recursion=allow_recursion,
            model=model,
            ledger=ledger,
        )

    return conductor_fn


def run_conductor(
    problem: str,
    *,
    n_models: int = len(POOL),
    max_steps: int = 5,
    max_depth: int = 2,
    allow_recursion: bool = True,
    model: str | None = None,
    worker_fn: WorkerFn | None = None,
    conductor_fn: ConductorFn | None = None,
    ledger: CostLedger | None = None,
) -> str:
    """Plan ``problem`` with the Conductor, execute the plan, return the final answer.

    Mirrors ``run_trinity``: one high-level entry returning ``str`` and accepting a
    ``CostLedger``. The planner (``conductor_fn``) and workers (``worker_fn``) are
    injectable seams — pass fakes for zero-network tests; the defaults wrap the
    real planner / ``call_worker``. A malformed plan or exhausted recursion yields
    ``FAILURE`` (``""``) via ``run_workflow``, never a crash.
    """
    if conductor_fn is None:
        conductor_fn = default_conductor_fn(
            n_models=n_models,
            max_steps=max_steps,
            allow_recursion=allow_recursion,
            model=model,
            ledger=ledger,
        )
    return run_workflow(
        problem,
        conductor_fn,
        n_models=n_models,
        max_steps=max_steps,
        max_depth=max_depth,
        worker_fn=worker_fn,
        ledger=ledger,
    )
