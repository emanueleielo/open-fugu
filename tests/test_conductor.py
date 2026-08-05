"""Tests for Conductor inference: planner wiring (call_spec mocked) + run_conductor
with injected seams. Zero network, zero spend."""
from __future__ import annotations

from open_fugu.scaffold import conductor as C
from open_fugu.scaffold.conductor import (
    conductor_spec,
    default_conductor_fn,
    plan_problem,
    run_conductor,
)
from open_fugu.scaffold.executor import run_plan
from open_fugu.scaffold.plan import Plan, Step
from open_fugu.workers.cost import CallRecord, CostLedger

# A valid planner reply (the three-list block parse_plan expects).
_PLAN_BLOCK = """```python
subtasks = ["analyze the problem", "produce the final answer"]
model_id = [0, 1]
access_list = [[], [0]]
```"""


def test_conductor_spec_resolution_order(monkeypatch):
    monkeypatch.delenv("FUGU_CONDUCTOR_MODEL", raising=False)
    assert conductor_spec().openrouter_model == C._DEFAULT_CONDUCTOR_MODEL
    monkeypatch.setenv("FUGU_CONDUCTOR_MODEL", "env/model")
    assert conductor_spec().openrouter_model == "env/model"
    # explicit arg beats env
    assert conductor_spec("explicit/model").openrouter_model == "explicit/model"
    # the planner is NOT a pool worker, but carries pricing so it is measurable
    assert conductor_spec().id == "conductor"
    assert conductor_spec().price_out > 0


def test_plan_problem_builds_prompt_calls_planner_and_parses(monkeypatch):
    """plan_problem: build prompt -> call_spec -> parse_plan, recording cost."""
    seen: dict = {}

    def fake_call_spec(spec, messages, *, max_tokens=4096, temperature=0.2, ledger=None):
        seen["spec_id"] = spec.id
        seen["n_messages"] = len(messages)
        rec = CallRecord(
            model_id=spec.id, tokens_in=10, tokens_out=20, cost_usd=0.001, text=_PLAN_BLOCK
        )
        if ledger is not None:
            ledger.add(rec)
        return rec

    monkeypatch.setattr(C, "call_spec", fake_call_spec)

    ledger = CostLedger()
    plan = plan_problem("What is 2+2?", n_models=4, ledger=ledger)
    assert plan is not None and plan.model_ids() == (0, 1)
    assert seen["spec_id"] == "conductor"
    assert seen["n_messages"] == 2  # system + human
    assert ledger.total_tokens() == 30  # the planner call was measured + recorded


def test_plan_problem_malformed_reply_returns_none(monkeypatch):
    monkeypatch.setattr(
        C,
        "call_spec",
        lambda spec, messages, **kw: CallRecord(
            model_id=spec.id, tokens_in=1, tokens_out=1, cost_usd=0.0, text="no plan here, sorry"
        ),
    )
    assert plan_problem("x", n_models=4) is None


def test_run_conductor_with_injected_seams_zero_network():
    """Full run with fake planner + fake workers: deterministic, no network."""
    def fake_conductor(problem: str) -> Plan:
        return Plan(steps=(Step("step A", 0, ()), Step("step B", 1, (0,))))

    seen: dict[int, str] = {}

    def fake_worker(idx: int, prompt: str) -> str:
        seen[idx] = prompt
        return f"answer-from-model-{idx}"

    final = run_conductor("Q", conductor_fn=fake_conductor, worker_fn=fake_worker)
    assert final == "answer-from-model-1"  # final answer = last step's output
    # step B (model 1) must see step A's output routed in via access_list=[0]
    assert "answer-from-model-0" in seen[1]


def test_run_conductor_malformed_plan_is_failure_not_crash():
    final = run_conductor("Q", conductor_fn=lambda p: None, worker_fn=lambda i, p: "x")
    assert final == ""  # FAILURE sentinel, no exception


def test_default_conductor_fn_returns_usable_planner(monkeypatch):
    """default_conductor_fn yields a fn the executor can call (incl. recursion)."""
    def fake_call_spec(spec, messages, *, ledger=None, **kw):
        rec = CallRecord(
            model_id=spec.id, tokens_in=1, tokens_out=1, cost_usd=0.0, text=_PLAN_BLOCK
        )
        if ledger is not None:
            ledger.add(rec)
        return rec

    monkeypatch.setattr(C, "call_spec", fake_call_spec)
    fn = default_conductor_fn(n_models=4)
    plan = fn("some problem")
    assert plan is not None and len(plan) == 2


def test_run_plan_with_large_step_budget_runs_every_step():
    plan = Plan(steps=tuple(Step(subtask=f"s{i}", model=0, access=()) for i in range(30)))
    calls: list[str] = []

    def worker_fn(model_index: int, prompt: str) -> str:
        calls.append(prompt)
        return f"out{len(calls)}"

    assert run_plan(plan, "q", max_steps=40, worker_fn=worker_fn) == "out30"
    assert len(calls) == 30
