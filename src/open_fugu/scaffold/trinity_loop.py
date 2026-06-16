"""Run the TRINITY cyclic 3-role loop as a LangGraph workflow.

TRINITY drives a single cyclic loop: at each turn the coordinator looks at the
*condensed* transcript ``O_k`` and decides **(which model, which role)**. The
three roles play off each other:

* **thinker** — analyze the problem, produce reasoning or a plan (NOT a final
  answer);
* **worker** — produce a concrete candidate answer using the transcript so far;
* **verifier** — check the latest candidate; if correct, emit ``ACCEPT`` (with
  the final answer), otherwise give a brief critique so the loop continues.

Each turn is appended to a condensed transcript kept deliberately small (the
paper's ``O_k``): the problem plus a short, truncated snippet per prior turn, so
coordinator/worker prompts stay bounded as the loop grows.

The loop **stops on ACCEPT or after ``max_turns`` (=5)**. The final answer is
the accepted candidate (the most recent worker answer at ACCEPT time); if no
ACCEPT by ``max_turns``, it is the last worker answer, or "" if none was made.

The graph is a single self-looping ``step`` node using ``Command(goto=...)`` to
loop or finish, with LangGraph's ``recursion_limit`` as a hard backstop beyond
our own turn counter. ``decide_fn`` and ``worker_fn`` are injectable so the loop
is unit-testable with zero network/model calls.
"""
from __future__ import annotations

from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from open_fugu.pool import POOL
from open_fugu.workers.cost import CostLedger, call_worker

# Type aliases for the injectable seams.
DecideFn = Callable[[str], tuple[int, str]]   # condensed transcript -> (model, role)
WorkerFn = Callable[[int, str, str], str]      # (model_index, role, prompt) -> text

# Per-turn snippet cap (chars) for the condensed transcript O_k. Keeps the
# coordinator/worker prompts bounded however long the loop runs.
_SNIPPET_CAP = 300

# LangGraph recursion_limit, a hard backstop beyond our turn counter. Each turn
# is one node visit; max 5 turns + START/END leaves generous headroom.
_RECURSION_LIMIT = 25


def _default_worker_fn(ledger: CostLedger | None = None) -> WorkerFn:
    """A `worker_fn` that runs the real worker for `POOL[index]` via `call_worker`."""

    def worker_fn(model_index: int, role: str, prompt: str) -> str:
        return call_worker(POOL[model_index].id, prompt, ledger=ledger).text

    return worker_fn


# ---------------------------------------------------------------------------
# Condensed transcript + role prompts
# ---------------------------------------------------------------------------

def condense(state: "TrinityState") -> str:
    """Render ``O_k``: the problem plus a short snippet of each prior turn.

    Each turn's text is truncated to `_SNIPPET_CAP` chars so the prompt stays
    bounded no matter how long the loop runs.
    """
    parts = [f"Problem:\n{state['problem']}"]
    for t in state["transcript"]:
        snippet = t["text"].strip()
        if len(snippet) > _SNIPPET_CAP:
            snippet = snippet[:_SNIPPET_CAP] + "…"
        parts.append(f"[turn {t['turn']} · {t['role']} · model {t['model']}] {snippet}")
    return "\n\n".join(parts)


def role_prompt(role: str, condensed: str) -> str:
    """Build the role-specific prompt from the condensed transcript ``O_k``."""
    if role == "thinker":
        instruction = (
            "You are the THINKER. Analyze the problem and the discussion so far. "
            "Produce reasoning or a plan toward a solution. Do NOT give a final answer."
        )
    elif role == "verifier":
        instruction = (
            "You are the VERIFIER. Check the latest candidate answer above for "
            "correctness. If it is correct, reply with the token ACCEPT followed by "
            "the final answer. If it is wrong, give a brief critique so the team can "
            "continue (do NOT write ACCEPT)."
        )
    else:  # worker (default)
        instruction = (
            "You are the WORKER. Using the discussion so far, produce a concrete, "
            "complete candidate answer to the problem."
        )
    return f"{condensed}\n\n{instruction}"


def is_accept(text: str) -> bool:
    """True if a verifier output signals acceptance (an ``ACCEPT`` token).

    Robust to surrounding punctuation/case, e.g. "ACCEPT.", "accept:" — matches
    ACCEPT as a standalone word, not as a substring of another word.
    """
    for raw in text.split():
        if raw.strip(".,:;!?\"'()[]").upper() == "ACCEPT":
            return True
    return False


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class TrinityState(TypedDict):
    problem: str
    transcript: list[dict]  # each: {turn, role, model, text}
    last_answer: str        # most recent worker candidate
    turn: int               # number of turns taken so far
    final: str
    accepted: bool


def _build_graph(decide_fn: DecideFn, worker_fn: WorkerFn, max_turns: int):
    """Compile the cyclic loop graph: one `step` node that loops via Command."""

    def step(state: TrinityState) -> Command:
        condensed = condense(state)
        model_index, role = decide_fn(condensed)
        prompt = role_prompt(role, condensed)
        text = worker_fn(model_index, role, prompt)

        turn = state["turn"]
        transcript = state["transcript"] + [
            {"turn": turn, "role": role, "model": model_index, "text": text}
        ]
        last_answer = text if role == "worker" else state["last_answer"]
        update: dict = {"transcript": transcript, "last_answer": last_answer}

        # Stop on verifier ACCEPT: the final answer is the accepted candidate
        # (the most recent worker answer).
        if role == "verifier" and is_accept(text):
            update["accepted"] = True
            update["final"] = last_answer
            return Command(goto=END, update=update)

        # Otherwise advance; stop once the turn budget is exhausted, returning
        # the last worker answer (or "" if none was produced).
        nxt = turn + 1
        update["turn"] = nxt
        if nxt >= max_turns:
            update["final"] = last_answer
            return Command(goto=END, update=update)
        return Command(goto="step", update=update)

    builder = StateGraph(TrinityState)
    builder.add_node("step", step)
    builder.add_edge(START, "step")
    return builder.compile()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_trinity(
    problem: str,
    decide_fn: DecideFn,
    *,
    worker_fn: WorkerFn | None = None,
    max_turns: int = 5,
    ledger: CostLedger | None = None,
) -> str:
    """Run the TRINITY cyclic loop and return the final answer.

    `decide_fn(condensed_transcript) -> (model_index, role)` is injected — in
    real use pass `TrinityCoordinator(...).decide`, in tests a fake. `worker_fn`
    `(model_index, role, prompt) -> str` is injectable; the default wraps
    `call_worker` (mapping index → POOL id, passing the ledger).

    The loop stops on the first verifier ACCEPT (final = accepted candidate) or
    after `max_turns` turns (final = last worker answer, or "" if none).
    """
    if worker_fn is None:
        worker_fn = _default_worker_fn(ledger)

    graph = _build_graph(decide_fn, worker_fn, max_turns)
    init: TrinityState = {
        "problem": problem,
        "transcript": [],
        "last_answer": "",
        "turn": 0,
        "final": "",
        "accepted": False,
    }
    result = graph.invoke(init, config={"recursion_limit": _RECURSION_LIMIT})
    return result["final"]
