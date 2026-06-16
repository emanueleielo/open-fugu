"""Evaluation harness: held-out benchmarks, baselines, accuracy/cost Pareto."""
from __future__ import annotations

from open_fugu.eval.math_mcq import verify_math, verify_mcq
from open_fugu.eval.sandbox import ExecResult, run_code, run_code_tests
from open_fugu.eval.verify import verify

__all__ = [
    "verify",
    "verify_math",
    "verify_mcq",
    "run_code",
    "run_code_tests",
    "ExecResult",
]
