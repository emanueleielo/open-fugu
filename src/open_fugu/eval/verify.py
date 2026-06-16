"""Unified verifier — one entry point used by both training loops.

Given a `Problem` and the model's raw answer, `verify` dispatches on the
problem's `verify_type` and returns a correctness score in [0, 1]:

  * MATH / MCQ -> binary (1.0 correct, 0.0 wrong)
  * CODE       -> fraction of hidden tests passed

The paper's reward discretization to {1, 0.5, 0} is applied later, in the
reward layer (Phase 5), not here — this module only judges correctness.
"""
from __future__ import annotations

from open_fugu.data.schema import Problem, VerifyType
from open_fugu.eval.math_mcq import verify_math, verify_mcq
from open_fugu.eval.sandbox import run_code_tests


def verify(problem: Problem, prediction: str, timeout: float = 10.0) -> float:
    """Return the correctness score in [0, 1] for `prediction` on `problem`."""
    if problem.verify_type is VerifyType.MATH:
        return verify_math(problem, prediction)
    if problem.verify_type is VerifyType.MCQ:
        return verify_mcq(problem, prediction)
    if problem.verify_type is VerifyType.CODE:
        return run_code_tests(problem, prediction, timeout=timeout)
    raise ValueError(f"unknown verify_type: {problem.verify_type!r}")
