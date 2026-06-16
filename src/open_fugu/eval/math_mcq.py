"""Verifiers for MATH and MCQ problem types.

Each verifier takes a Problem and the model's raw text output and returns a
float correctness score in [0, 1] (binary: 1.0 = correct, 0.0 = incorrect).
"""
from __future__ import annotations

import logging
import re
import threading

from math_verify import parse, verify

from open_fugu.data.schema import Problem

# Off the main thread we disable math-verify's signal-based timeout, which makes
# it log a per-call "Timeout is disabled" warning. Silence that one noisy logger
# so concurrent fitness runs (thousands of calls) don't flood the output.
logging.getLogger("math_verify").setLevel(logging.ERROR)
logging.getLogger("latex2sympy2_extended").setLevel(logging.ERROR)


def verify_math(problem: Problem, prediction: str) -> float:
    """Return 1.0 if prediction is mathematically equivalent to the gold answer.

    Uses math-verify for symbolic/numeric equivalence so we don't hand-roll
    math equality. Parse exceptions are caught and treated as 0.0.

    Thread-safety: math-verify's default timeout uses ``signal.alarm()``, which
    only works in the main thread and raises in worker threads — so off the main
    thread we disable that timeout (``parsing_timeout=None`` /
    ``timeout_seconds=None``) and rely on this function's own ``except`` guard.
    Concurrent fitness evaluation calls `verify` from worker threads, so this is
    required for the parallel path to score correctly.
    """
    gold = problem.answer or ""
    on_main = threading.current_thread() is threading.main_thread()
    parse_timeout = 5 if on_main else None
    verify_timeout = 5 if on_main else None
    try:
        gold_parsed = parse(gold, parsing_timeout=parse_timeout)
        pred_parsed = parse(prediction, parsing_timeout=parse_timeout)
        if not gold_parsed or not pred_parsed:
            return 0.0
        return 1.0 if verify(gold_parsed, pred_parsed, timeout_seconds=verify_timeout) else 0.0
    except Exception:
        return 0.0


# Regex to find a single-letter choice (A-Z) that is not part of a longer word.
# We scan the whole text and take the LAST match so that a final "The answer is C"
# wins over any stray letters earlier in the reasoning.
_LETTER_RE = re.compile(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])")


def _extract_choice(prediction: str, choices: list[str]) -> int | None:
    """Return the 0-based index of the chosen option, or None if unresolvable.

    Resolution order (takes the last unambiguous signal):
    1. Letter mention (A→0, B→1, …).
    2. Raw integer index mention.
    3. Full option-text substring match (longest match wins).
    """
    # --- 1. Letter scan (last match wins) ---
    letter_idx: int | None = None
    for m in _LETTER_RE.finditer(prediction):
        char = m.group(1).upper()
        idx = ord(char) - ord("A")
        if 0 <= idx < len(choices):
            letter_idx = idx

    if letter_idx is not None:
        return letter_idx

    # --- 2. Bare integer index ---
    int_matches = re.findall(r"\b(\d+)\b", prediction)
    if int_matches:
        idx = int(int_matches[-1])
        if 0 <= idx < len(choices):
            return idx

    # --- 3. Option-text substring (longest match to avoid false positives) ---
    best_idx: int | None = None
    best_len = 0
    pred_lower = prediction.lower()
    for i, choice in enumerate(choices):
        if choice.lower() in pred_lower and len(choice) > best_len:
            best_len = len(choice)
            best_idx = i

    return best_idx


def verify_mcq(problem: Problem, prediction: str) -> float:
    """Return 1.0 if the model's chosen option matches the gold index.

    Gold is problem.answer, a string index into problem.choices (e.g. "2").
    The prediction may express the answer as a letter (A/B/C/D…), a raw index,
    or the full option text.
    """
    if problem.answer is None or not problem.choices:
        return 0.0

    try:
        gold_idx = int(problem.answer)
    except ValueError:
        return 0.0

    pred_idx = _extract_choice(prediction, problem.choices)
    if pred_idx is None:
        return 0.0

    return 1.0 if pred_idx == gold_idx else 0.0
