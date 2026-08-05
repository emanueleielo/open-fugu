"""Execute a Conductor Plan as a LangGraph workflow.

A workflow is the plan's steps run in index order. Because every `step.access`
references only earlier steps (j < i), index order is already a valid execution
order — no topological sort is needed. Each step's worker sees ONLY the original
problem plus the outputs of the steps named in `step.access` (faithful context
routing). The final answer is the output of the LAST step.

The graph is a single self-looping node that runs the step at `cursor`, then
uses `Command(goto=...)` to advance to itself or to END. We do NOT use `Send`:
correctness requires index order (a later step may read an earlier step's
output), so genuine parallelism is unsafe in general and sequential execution
is both correct and simpler.

Recursion: a step whose model index == `n_models` delegates its subtask back to
the Conductor, which produces a sub-plan executed by this same engine. Recursion
is bounded twice — an explicit `max_depth` counter AND LangGraph's
`recursion_limit` as a hard backstop on graph invocation.

`worker_fn` and `conductor_fn` are injectable so the graph is unit-testable with
zero network/model calls.
"""
from __future__ import annotations

from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from open_fugu.pool import POOL
from open_fugu.scaffold.plan import Plan
from open_fugu.workers.cost import CostLedger, call_worker

# Type aliases for the injectable seams.
WorkerFn = Callable[[int, str], str]
ConductorFn = Callable[[str], "Plan | None"]

# Returned when a workflow has no plan to run (None/invalid conductor output,
# or recursion that cannot proceed). A clear, documented failure value.
FAILURE = ""

# LangGraph recursion_limit must comfortably exceed our own step budget. Each
# step is one node visit; max 5 steps + START/END leaves generous headroom.
_RECURSION_LIMIT = 25


def _default_worker_fn(ledger: CostLedger | None = None) -> WorkerFn:
    """A `worker_fn` that calls the real worker for `POOL[index]` via `call_worker`."""

    def worker_fn(model_index: int, prompt: str) -> str:
        return call_worker(POOL[model_index].id, prompt, ledger=ledger).text

    return worker_fn


def _build_context(plan: Plan, problem: str, outputs: dict[int, str], i: int) -> str:
    """Assemble the routed prompt for step *i*: problem + accessed outputs only.

    Access is enforced here, not trusted from the plan: only outputs whose index
    is in `step.access` are included, and an index not yet computed is skipped.
    """
    step = plan.steps[i]
    parts = [f"Problem:\n{problem}", ""]
    for j in step.access:
        if j in outputs:  # skip not-yet-computed refs (shouldn't happen in order)
            parts.append(f"Result of subtask {j}:\n{outputs[j]}")
            parts.append("")
    parts.append(f"Your subtask:\n{step.subtask}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class WorkflowState(TypedDict):
    problem: str
    plan: Plan
    outputs: dict[int, str]
    cursor: int  # index of the next step to run
    final: str


def _build_graph(worker_fn: WorkerFn, conductor_fn: ConductorFn | None,
                 n_models: int, max_steps: int, max_depth: int,
                 ledger: CostLedger | None):
    """Compile the step-runner graph. One node that loops over the plan's steps."""

    def run_step(state: WorkflowState) -> Command:
        plan = state["plan"]
        i = state["cursor"]
        step = plan.steps[i]
        prompt = _build_context(plan, state["problem"], state["outputs"], i)

        if step.model == n_models:
            # Recurse: delegate the subtask back to the Conductor.
            result = _run_recursive(step.subtask)
        else:
            result = worker_fn(step.model, prompt)

        outputs = {**state["outputs"], i: result}
        # The final answer is always the output of the last step.
        update: dict = {"outputs": outputs, "final": result}

        nxt = i + 1
        if nxt >= len(plan):
            return Command(goto=END, update=update)
        update["cursor"] = nxt
        return Command(goto="run_step", update=update)

    def _run_recursive(subtask: str) -> str:
        if conductor_fn is None:
            return FAILURE
        return run_workflow(
            subtask,
            conductor_fn,
            n_models=n_models,
            max_steps=max_steps,
            max_depth=max_depth - 1,
            worker_fn=worker_fn,
            ledger=ledger,
        )

    builder = StateGraph(WorkflowState)
    builder.add_node("run_step", run_step)
    builder.add_edge(START, "run_step")
    return builder.compile()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_plan(
    plan: Plan,
    problem: str,
    *,
    n_models: int = len(POOL),
    worker_fn: WorkerFn | None = None,
    conductor_fn: ConductorFn | None = None,
    max_steps: int = 5,
    max_depth: int = 2,
    ledger: CostLedger | None = None,
) -> str:
    """Execute a KNOWN plan and return its final answer (output of the last step).

    `worker_fn(model_index, prompt) -> str` is injectable; the default wraps
    `call_worker` (mapping index → POOL id, passing the ledger). `conductor_fn`
    is only needed if the plan contains recurse steps (model == n_models).

    An empty plan, or a plan exceeding `max_steps`, returns `FAILURE` ("").
    """
    if len(plan) == 0 or len(plan) > max_steps:
        return FAILURE
    if worker_fn is None:
        worker_fn = _default_worker_fn(ledger)

    graph = _build_graph(worker_fn, conductor_fn, n_models, max_steps, max_depth, ledger)
    init: WorkflowState = {
        "problem": problem,
        "plan": plan,
        "outputs": {},
        "cursor": 0,
        "final": FAILURE,
    }
    # One node visit per step: scale the backstop with the step budget so a caller
    # raising max_steps does not hit GraphRecursionError on a valid plan.
    limit = max(_RECURSION_LIMIT, len(plan) + 5)
    result = graph.invoke(init, config={"recursion_limit": limit})
    return result["final"]


def run_workflow(
    problem: str,
    conductor_fn: ConductorFn,
    *,
    n_models: int = len(POOL),
    max_steps: int = 5,
    max_depth: int = 2,
    worker_fn: WorkerFn | None = None,
    ledger: CostLedger | None = None,
) -> str:
    """Full entry: get a Plan from the Conductor, then execute it.

    Calls `conductor_fn(problem)` for a Plan (or None). A None/invalid plan, or
    exhausted recursion depth (`max_depth <= 0`), returns `FAILURE` ("") — a
    clear, documented failure value, no crash.
    """
    if max_depth <= 0:
        return FAILURE
    plan = conductor_fn(problem)
    if plan is None:
        return FAILURE
    return run_plan(
        plan,
        problem,
        n_models=n_models,
        worker_fn=worker_fn,
        conductor_fn=conductor_fn,
        max_steps=max_steps,
        max_depth=max_depth,
        ledger=ledger,
    )
