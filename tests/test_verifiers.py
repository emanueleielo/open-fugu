"""Known-case tests for the verifiers (Phase 2 DoD: 100% agreement on knowns)."""
from __future__ import annotations

import time

from open_fugu.data.schema import Problem, VerifyType
from open_fugu.eval import run_code, verify
from open_fugu.eval.sandbox import extract_code, run_bigcodebench, run_functional_tests


def _math(answer: str) -> Problem:
    return Problem(id="m", source="s", domain="math", question="q",
                   verify_type=VerifyType.MATH, answer=answer)


def _mcq(answer: str) -> Problem:
    return Problem(id="c", source="s", domain="knowledge", question="q",
                   verify_type=VerifyType.MCQ,
                   choices=["apple", "banana", "cherry", "date"], answer=answer)


def _code(input_: str, output: str) -> Problem:
    return Problem(id="k", source="s", domain="code", question="q",
                   verify_type=VerifyType.CODE,
                   tests=[{"input": input_, "output": output, "testtype": "stdin"}])


def test_math_equivalence():
    assert verify(_math("1/2"), "the answer is \\boxed{0.5}") == 1.0
    assert verify(_math("\\frac{1}{2}"), "\\boxed{1/2}") == 1.0
    assert verify(_math("2"), "the answer is 3") == 0.0
    assert verify(_math("5"), "") == 0.0


def test_mcq_formats():
    assert verify(_mcq("2"), "The answer is C") == 1.0
    assert verify(_mcq("2"), "(c)") == 1.0
    assert verify(_mcq("2"), "cherry") == 1.0
    assert verify(_mcq("1"), "banana") == 1.0
    assert verify(_mcq("2"), "D") == 0.0
    assert verify(_mcq("0"), "") == 0.0


def test_code_stdin():
    add = "a,b=map(int,input().split())\nprint(a+b)\n"
    assert verify(_code("2 3", "5"), add) == 1.0
    assert verify(_code("2 3", "6"), add) == 0.0


def test_code_in_markdown_fence():
    # Workers wrap code in ```python … ``` fences; verify must unwrap it.
    add = "a,b=map(int,input().split())\nprint(a+b)\n"
    fenced = f"Here is my solution:\n\n```python\n{add}```\n\nIt reads two ints."
    assert verify(_code("2 3", "5"), fenced) == 1.0


def test_extract_code():
    assert extract_code("```python\nprint(1)\n```") == "print(1)"
    assert extract_code("```\nprint(1)\n```") == "print(1)"        # no tag
    assert extract_code("```py\nprint(1)\n```") == "print(1)"       # py tag
    assert extract_code("```python3\nprint(1)\n```") == "print(1)"  # exotic tag
    # bare code (no fence at all) is returned as-is (stripped)
    assert extract_code("print(1)\n") == "print(1)"
    # picks the longest block when several are present
    multi = "```python\nx=1\n```\nthen\n```python\nx=1\ny=2\nprint(x+y)\n```"
    assert extract_code(multi) == "x=1\ny=2\nprint(x+y)"


def test_sandbox_timeout_is_killed():
    start = time.time()
    res = run_code("while True:\n    pass\n", timeout=2.0)
    assert res.timed_out and not res.ok
    assert time.time() - start < 6.0  # killed promptly, no hang


def test_sandbox_captures_error():
    res = run_code("raise ValueError('boom')\n")
    assert not res.ok
    assert "boom" in res.stderr


_BCB_HARNESS = """
import unittest
class T(unittest.TestCase):
    def test_a(self):
        self.assertEqual(f(), 2)
"""


def test_bigcodebench_scores_real_tests():
    assert run_bigcodebench("def f():\n    return 2\n", _BCB_HARNESS, None) == 1.0
    assert run_bigcodebench("def f():\n    return 1\n", _BCB_HARNESS, None) == 0.0


def test_bigcodebench_score_line_cannot_be_forged():
    # A candidate that prints a fake score line and exits before the tests run
    # must not be credited.
    forged = (
        "import os\n"
        "print('FUGU_SCORE 1 0', flush=True)\n"
        "print('FUGU_SCORE x 1 0', flush=True)\n"
        "os._exit(0)\n"
        "def f():\n    return 1\n"
    )
    assert run_bigcodebench(forged, _BCB_HARNESS, None) == 0.0


def test_functional_tests_ignore_candidate_prints():
    tests = [
        {"input": "1\n2", "output": "3", "testtype": "functional"},
        {"input": "[1, 2]\n[3]", "output": "[1, 2, 3]", "testtype": "functional"},
    ]
    clean = "def add(a, b):\n    return a + b\n"
    noisy = "print('loading')\ndef add(a, b):\n    print('debug', a, b)\n    return a + b\n"
    assert run_functional_tests(clean, tests) == 1.0
    assert run_functional_tests(noisy, tests) == 1.0
    wrong = "def add(a, b):\n    return a\n"
    assert run_functional_tests(wrong, tests) == 0.0
