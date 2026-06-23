"""Tests for the Phase 0 harness fixes.

Covers:
  0.1 – as_prompt() includes MCQ options + single-letter instruction
  0.2 – GPQA shuffle is deterministic and spreads gold index across 0-3
  0.3 – _extract_choice anchored cascade (lowercase article trap)
  0.4 – e-notation math verify + rlpr dropped from _DEFAULT_SOURCES
  0.5 – run_trinity trace seam (routing records injected)

All tests run OFFLINE (no network / API calls).
"""
from __future__ import annotations

from open_fugu.data.schema import Problem, VerifyType
from open_fugu.eval.verify import verify
from open_fugu.eval.math_mcq import _extract_choice
from open_fugu.data.build import _DEFAULT_SOURCES
from open_fugu.data import loaders
from open_fugu.data.loaders import load_gpqa_diamond
from open_fugu.scaffold.trinity_loop import run_trinity


# ---------------------------------------------------------------------------
# Local helpers (mirror test_verifiers.py style, extended signatures)
# ---------------------------------------------------------------------------

def _mcq(question: str, choices: list[str], answer: str) -> Problem:
    return Problem(
        id="c",
        source="s",
        domain="knowledge",
        question=question,
        verify_type=VerifyType.MCQ,
        choices=choices,
        answer=answer,
    )


def _math(answer: str) -> Problem:
    return Problem(
        id="m",
        source="s",
        domain="math",
        question="q",
        verify_type=VerifyType.MATH,
        answer=answer,
    )


# ---------------------------------------------------------------------------
# fix 0.1 — as_prompt() includes lettered MCQ options
# ---------------------------------------------------------------------------

def test_as_prompt_mcq_includes_options():
    p = _mcq("Capital of France?", ["Paris", "London", "Rome", "Berlin"], "0")
    s = p.as_prompt()
    assert "A) Paris" in s and "B) London" in s and "C) Rome" in s and "D) Berlin" in s
    assert "single letter" in s.lower()
    assert "Capital of France?" in s
    m = _math("4")  # noqa: F841 — kept to mirror the specification exactly
    m_p = Problem(
        id="m",
        source="s",
        domain="math",
        question="2+2?",
        verify_type=VerifyType.MATH,
        answer="4",
    )
    assert m_p.as_prompt() == "2+2?"      # non-MCQ is the bare question


# ---------------------------------------------------------------------------
# fix 0.3 — _extract_choice anchored cascade
# ---------------------------------------------------------------------------

def test_extract_choice_anchored():
    ch = ["Apple", "Banana", "Cherry", "Date"]
    # leading token B wins; trailing article "a" in "a capital city" is ignored
    assert _extract_choice("B) Paris because it is a capital city", ch) == 1
    assert _extract_choice("Answer: D", ch) == 3
    assert _extract_choice("The answer is C", ch) == 2
    assert _extract_choice("(c)", ch) == 2
    assert _extract_choice("Cherry", ch) == 2                              # full-text match
    assert _extract_choice("", ch) is None
    # lowercase article "a" must NOT map to index 0
    assert _extract_choice("It is simply a matter of opinion", ch) is None


# ---------------------------------------------------------------------------
# fix 0.4 — e-notation math verification
# ---------------------------------------------------------------------------

def test_verify_math_enotation():
    assert verify(_math("297000"), "\\boxed{2.97e5}") == 1.0
    assert verify(_math("297000"), "the result is 2.97e5") == 1.0
    assert verify(_math("297000"), "2.97E+5") == 1.0
    assert verify(_math("297000"), "the answer is 3e5") == 0.0    # 300000 not within tolerance
    assert verify(_math("2"), "the answer is 3") == 0.0           # regression guard


# ---------------------------------------------------------------------------
# fix 0.4 — rlpr dropped from _DEFAULT_SOURCES
# ---------------------------------------------------------------------------

def test_rlpr_dropped():
    assert "rlpr" not in _DEFAULT_SOURCES
    assert _DEFAULT_SOURCES == ["math500", "mmlu", "livecodebench"]


# ---------------------------------------------------------------------------
# fix 0.2 — GPQA shuffle is deterministic and spreads the gold index
# ---------------------------------------------------------------------------

def test_gpqa_shuffle_deterministic_and_spread(monkeypatch):
    fake = [
        {
            "Question": f"q{i}",
            "Correct Answer": f"correct{i}",
            "Incorrect Answer 1": f"w{i}a",
            "Incorrect Answer 2": f"w{i}b",
            "Incorrect Answer 3": f"w{i}c",
            "Subdomain": "physics",
        }
        for i in range(20)
    ]
    monkeypatch.setattr("open_fugu.data.loaders.load_dataset", lambda *a, **k: fake)
    probs = load_gpqa_diamond()
    assert len(probs) == 20
    # gold index points at the correct answer text for every problem
    for i, p in enumerate(probs):
        assert p.choices[int(p.answer)] == f"correct{i}"
    # gold index is NOT always 0 (the bug) — it spreads
    golds = [int(p.answer) for p in probs]
    assert len(set(golds)) > 1
    # deterministic across calls
    probs2 = load_gpqa_diamond()
    assert [p.answer for p in probs2] == [p.answer for p in probs]
    assert [p.choices for p in probs2] == [p.choices for p in probs]


# ---------------------------------------------------------------------------
# fix 0.5 — run_trinity exposes a trace seam
# ---------------------------------------------------------------------------

def test_routing_trace_seam():
    calls = {"n": 0}

    def decide(_c):
        seq = [(0, "worker"), (0, "verifier")]
        d = seq[min(calls["n"], len(seq) - 1)]
        calls["n"] += 1
        return d

    def work(idx, role, prompt):
        return "ACCEPT the final answer" if role == "verifier" else "candidate 42"

    tr = []
    out = run_trinity("p", decide, worker_fn=work, max_turns=3, trace=tr)
    assert isinstance(out, str)
    assert len(tr) == 2
    assert set(tr[0]) == {"turn", "model", "role", "accepted"}
    assert tr[0]["role"] == "worker" and tr[0]["accepted"] is False
    assert tr[-1]["role"] == "verifier" and tr[-1]["accepted"] is True
    # backward compat: omitting trace still returns a string
    calls["n"] = 0
    out2 = run_trinity("p", decide, worker_fn=work, max_turns=3)
    assert isinstance(out2, str)
