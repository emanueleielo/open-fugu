"""Tests for the Conductor scaffold: plan parsing, prompt/parser consistency,
and LangGraph execution (context routing + bounded recursion). No network."""
from __future__ import annotations

import re

from open_fugu.scaffold import (
    FEW_SHOT,
    Plan,
    Step,
    parse_plan,
    run_plan,
    run_workflow,
)


def test_parse_plan_valid_and_invalid():
    clean = 'subtasks=["a","b"]\nmodel_id=[0,1]\naccess_list=[[],[0]]'
    p = parse_plan(clean, n_models=8)
    assert p is not None and len(p) == 2 and p.model_ids() == (0, 1)
    # recurse sentinel accepted
    assert parse_plan('subtasks=["a"]\nmodel_id=[8]\naccess_list=[[]]', 8) is not None
    # rejections -> None (training treats as reward 0)
    assert parse_plan('subtasks=["a","b"]\nmodel_id=[0]\naccess_list=[[],[0]]', 8) is None  # length
    assert parse_plan('subtasks=["a","b"]\nmodel_id=[0,1]\naccess_list=[[1],[]]', 8) is None  # forward ref
    assert parse_plan('subtasks=["a"]\nmodel_id=[9]\naccess_list=[[]]', 8) is None  # out of range
    assert parse_plan("garbage, no lists", 8) is None


def test_few_shot_examples_parse():
    # every hand-written few-shot answer must parse with the real parser
    for ex in FEW_SHOT:
        assert parse_plan(ex["answer"], n_models=8) is not None, ex["domain"]


def test_executor_context_routing():
    seen: dict[int, list[int]] = {}

    def fake_worker(idx: int, prompt: str) -> str:
        seen[idx] = sorted(int(s) for s in re.findall(r"Result of subtask (\d+)", prompt))
        return f"out{idx}"

    plan = Plan(steps=(Step("a", 0, ()), Step("b", 1, (0,)), Step("c", 2, (0, 1))))
    final = run_plan(plan, "P", worker_fn=fake_worker)
    assert seen == {0: [], 1: [0], 2: [0, 1]}  # each step sees only its access set
    assert final == "out2"  # final answer = last step output


def test_executor_recursion_terminates():
    calls = {"n": 0}

    def always_recurse(problem: str) -> Plan:
        calls["n"] += 1
        return Plan(steps=(Step("hard", 8, ()),))  # model 8 == n_models -> recurse

    result = run_workflow("P", always_recurse, n_models=8, max_depth=2,
                          worker_fn=lambda i, p: "x")
    assert result == ""  # bounded by max_depth, no hang
    assert calls["n"] == 2


def test_executor_malformed_plan():
    assert run_workflow("P", lambda p: None) == ""
    assert run_plan(Plan(steps=()), "P", worker_fn=lambda i, p: "x") == ""
