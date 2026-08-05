"""Tests for the TRINITY cyclic loop (torch-free, fakes injected).

The coordinator module (trinity_head.TrinityCoordinator) needs torch + the 0.6B
model, so it is exercised in manual/integration runs, not in this fast unit suite.
The loop itself is torch-free, so these tests run on a core-only install (CI).
"""
from __future__ import annotations

from open_fugu.scaffold import extract_thought, is_accept, parse_thinker, run_trinity


def test_is_accept_robust():
    assert is_accept("ACCEPT the answer is 42")
    assert is_accept("accept: 42")
    assert is_accept("...so, ACCEPT.")
    assert not is_accept("UNACCEPTABLE")
    assert not is_accept("accepting the task")
    assert not is_accept("no")


def test_is_accept_first_verdict_wins():
    assert not is_accept("REJECT — I cannot ACCEPT this answer.")
    assert not is_accept("**REJECT**: the response should not be ACCEPTed; ACCEPT only if fixed")
    assert is_accept("**ACCEPT** — no reason to REJECT it.")


def test_loop_stops_on_accept():
    script = [(3, "thinker"), (0, "worker"), (5, "verifier")]
    seen: list[tuple[int, str]] = []

    def decide(_condensed: str) -> tuple[int, str]:
        return script[min(len(seen), 2)]

    def worker(idx: int, role: str, prompt: str) -> str:
        seen.append((idx, role))
        if role == "verifier":
            return "ACCEPT: the answer is 42"
        if role == "worker":
            return "candidate: 42"
        return "thinking..."

    final = run_trinity("solve", decide, worker_fn=worker)
    assert final == "candidate: 42"
    assert [r for _, r in seen] == ["thinker", "worker", "verifier"]


def test_loop_terminates_without_accept():
    calls: list[str] = []

    def decide(_condensed: str) -> tuple[int, str]:
        return (0, "verifier") if len(calls) % 2 else (0, "worker")

    def worker(idx: int, role: str, prompt: str) -> str:
        calls.append(role)
        return "candidate X" if role == "worker" else "not yet"

    final = run_trinity("solve", decide, worker_fn=worker, max_turns=5)
    assert len(calls) == 5  # bounded by max_turns, no hang
    assert final == "candidate X"  # last worker answer


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def test_extract_thought():
    assert extract_thought("<think>plan here</think> answer") == "plan here"
    # no <think> block -> whole reply (stray tags stripped)
    assert extract_thought("just the answer") == "just the answer"


def test_parse_thinker():
    role, sug = parse_thinker(
        "analysis...\n<suggestion>check the base case</suggestion>\n"
        "<suggested_role>verifier</suggested_role>"
    )
    assert role == "verifier" and sug == "check the base case"
    # solver maps to our internal 'worker'
    role, sug = parse_thinker("<suggested_role>solver</suggested_role>")
    assert role == "worker" and sug is None
    # an unsupported/absent role -> no override
    assert parse_thinker("no tags here") == (None, None)


# ---------------------------------------------------------------------------
# Thinker control channel: <suggested_role> override + <suggestion> injection
# ---------------------------------------------------------------------------

def test_thinker_suggested_role_overrides_next_turn():
    """A thinker's <suggested_role> overrides the head's choice on the NEXT turn,
    consumed once. Here the head would pick 'thinker' again at turn 1, but the
    turn-0 thinker forces a 'worker'."""
    roles_run: list[str] = []

    def decide(_obs: str) -> tuple[int, str]:
        return (0, "thinker")  # head always wants a thinker

    def worker(idx: int, role: str, prompt: str) -> str:
        roles_run.append(role)
        if role == "thinker":
            return "<suggestion>do it</suggestion><suggested_role>solver</suggested_role>"
        return "the answer"  # worker

    run_trinity("q", decide, worker_fn=worker, max_turns=3)
    # turn0 thinker -> arms override 'worker'; turn1 forced worker (consumes);
    # turn2 head wants thinker again (override already consumed).
    assert roles_run == ["thinker", "worker", "thinker"]


def test_thinker_suggestion_injected_into_next_worker_prompt():
    seen_prompts: list[str] = []
    script = [(0, "thinker"), (0, "worker")]

    def decide(_obs: str) -> tuple[int, str]:
        return script[min(len(seen_prompts), 1)]

    def worker(idx: int, role: str, prompt: str) -> str:
        seen_prompts.append(prompt)
        if role == "thinker":
            return "<suggestion>use induction</suggestion><suggested_role>solver</suggested_role>"
        return "answer"

    run_trinity("prove it", decide, worker_fn=worker, max_turns=2)
    # the worker prompt (2nd call) carries the injected suggestion
    assert "use induction" in seen_prompts[1]


def test_obs_updated_only_by_solver_reference_thoughts():
    """O_k accumulates the solver's <think> as <reference_thought_N>; thinker and
    verifier turns do NOT modify it."""
    obs_seen: list[str] = []
    script = [(0, "worker"), (0, "thinker"), (0, "worker")]

    def decide(obs: str) -> tuple[int, str]:
        obs_seen.append(obs)
        return script[min(len(obs_seen) - 1, 2)]

    def worker(idx: int, role: str, prompt: str) -> str:
        if role == "worker":
            return "<think>step reasoning</think> final"
        return "<suggestion>x</suggestion><suggested_role>solver</suggested_role>"

    run_trinity("Q", decide, worker_fn=worker, max_turns=3)
    # turn0 obs == query; turn1 (after solver) has one reference_thought;
    # turn2 obs unchanged by the thinker turn (still exactly one reference_thought).
    assert obs_seen[0] == "Q"
    assert obs_seen[1].count("reference_thought_0") == 2  # open+close tags
    assert obs_seen[1] == obs_seen[2]  # thinker did not touch O_k


# ---------------------------------------------------------------------------
# Cold verifier
# ---------------------------------------------------------------------------

def test_cold_verifier_terminates_with_empty_answer():
    """Faithful default: a verifier before any solver answer ends the run with an
    empty final (⇒ reward 0)."""
    calls: list[str] = []

    def decide(_obs: str) -> tuple[int, str]:
        return (0, "verifier")

    def worker(idx: int, role: str, prompt: str) -> str:
        calls.append(role)
        return "ACCEPT"

    final, accepted = run_trinity("q", decide, worker_fn=worker, return_accepted=True)
    assert final == "" and accepted is False
    assert calls == []  # no worker was ever dispatched


def test_cold_verifier_reroute_runs_a_worker():
    """The reroute knob turns a cold verifier into a worker (reference deviation)."""
    roles_run: list[str] = []
    script = [(0, "verifier"), (0, "verifier")]

    def decide(_obs: str) -> tuple[int, str]:
        return script[min(len(roles_run), 1)]

    def worker(idx: int, role: str, prompt: str) -> str:
        roles_run.append(role)
        return "answer" if role == "worker" else "ACCEPT 42"

    final = run_trinity("q", decide, worker_fn=worker, cold_verifier="reroute", max_turns=3)
    # turn0 cold verifier -> rerouted to worker; turn1 verifier ACCEPTs the answer.
    assert roles_run == ["worker", "verifier"]
    assert final == "answer"


def test_large_max_turns_ends_on_turn_budget_not_recursion_error():
    # Always-worker policy never ACCEPTs: the run must stop after max_turns turns.
    trace: list = []
    out = run_trinity(
        "q", lambda obs: (0, "worker"), worker_fn=lambda m, r, p: "draft",
        max_turns=40, trace=trace,
    )
    assert out == "draft" and len(trace) == 40
