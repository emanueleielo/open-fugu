"""Verifiers for MATH and MCQ problem types.

Each verifier takes a Problem and the model's raw text output and returns a
float correctness score in [0, 1] (binary: 1.0 = correct, 0.0 = incorrect).
"""
from __future__ import annotations

import logging
import math
import re
import threading

from math_verify import parse, verify

from open_fugu.data.schema import Problem

# Off the main thread we disable math-verify's signal-based timeout, which makes
# it log a per-call "Timeout is disabled" warning. Silence that one noisy logger
# so concurrent fitness runs (thousands of calls) don't flood the output.
logging.getLogger("math_verify").setLevel(logging.ERROR)
logging.getLogger("latex2sympy2_extended").setLevel(logging.ERROR)

# Numeric-salvage helpers: let "2.97e5" match "297000" (and comma/$/unit forms)
# when math-verify's symbolic comparison misses the equivalence.
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_NUM_TOKEN_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")


def _to_float(s: str | None) -> float | None:
    """Parse a single numeric string to float, or None if not cleanly numeric.

    Handles scientific notation (``2.97e5``, ``2.97E+5``), a leading ``$``,
    thousands commas, and a single trailing unit word or ``%``.
    """
    if s is None:
        return None
    t = s.strip().replace("$", "").replace(",", "").strip()
    t = re.sub(r"\s*%$", "", t)          # trailing percent
    t = re.sub(r"\s*[A-Za-z]+$", "", t)  # trailing unit word (keeps "e5" exponents)
    t = t.strip()
    if not t:
        return None
    try:
        return float(t)
    except ValueError:
        return None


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
    result = 0.0
    try:
        gold_parsed = parse(gold, parsing_timeout=parse_timeout)
        pred_parsed = parse(prediction, parsing_timeout=parse_timeout)
        if gold_parsed and pred_parsed:
            result = 1.0 if verify(gold_parsed, pred_parsed, timeout_seconds=verify_timeout) else 0.0
    except Exception:
        result = 0.0

    if result == 1.0:
        return result

    # Numeric salvage: if gold is a clean number, compare it against the
    # prediction's number (last \boxed{} or last numeric token) so e-notation,
    # comma and unit forms ("2.97e5" == "297000") still count as correct. This
    # only ever upgrades a 0.0 to 1.0 — never the reverse — so it can't break a
    # case math-verify already scored as correct.
    g = _to_float(gold)
    if g is None:
        return result
    boxed = _BOXED_RE.findall(prediction)
    if boxed:
        p = _to_float(boxed[-1])
    else:
        tokens = _NUM_TOKEN_RE.findall(prediction)
        p = _to_float(tokens[-1]) if tokens else None
    if p is None:
        return result
    if math.isclose(g, p, rel_tol=1e-4, abs_tol=1e-9):
        return 1.0
    return result


# --- Choice-extraction regexes (anchored cascade, see _extract_choice) -------

# 1. Answer-cue (lm-eval style): a cue word, an optional connector, an optional
#    "(", a single letter, an optional ")". Scanned over the whole text.
_ANSWER_CUE_RE = re.compile(
    r"\b(?:answer|option|choice|ans)\b\s*(?:is\b|[:=]|->)?\s*\(?\s*([A-Za-z])\)?",
    re.IGNORECASE,
)

# 2. Leading single-letter token on a line: optional "(", one letter, optional
#    ")", where the letter MUST be followed by ")", ".", ":" or end-of-line — not
#    another letter and not a bare space. Accepts "(c)", "B)", "B.", "B:", "B";
#    rejects "Boston", "cherry", "A capital ...".
_LEADING_TOKEN_RE = re.compile(r"^\(?([A-Za-z])\)?(?=[\).:]|$)")

# 3. A standalone UPPERCASE A–D letter — uppercase only, so a lowercase article
#    "a" or pronoun "i" can never be mistaken for a choice.
_UPPER_AD_RE = re.compile(r"(?<![A-Za-z])([A-D])(?![A-Za-z])")

# Strip simple markdown emphasis / inline-code markers before matching.
_MD_STRIP_RE = re.compile(r"[*`]+")


def _clean(text: str) -> str:
    """Drop markdown ``*``/``**``/backtick markers and surrounding whitespace."""
    return _MD_STRIP_RE.sub("", text).strip()


def _extract_choice(prediction: str, choices: list[str]) -> int | None:
    """Return the 0-based index of the chosen option, or None if unresolvable.

    Anchored cascade — the FIRST step that resolves an in-bounds index wins:

    1. Answer-cue regex over the whole text ("answer is C", "Answer: D"); last
       valid match wins.
    2. Leading single-letter token on the last non-empty line ("(c)", "B)").
    3. Standalone UPPERCASE A–D on the last non-empty line (last match wins).
    4. Full choice-TEXT substring match over the whole text (longest match wins).
    5. Bare integer index — the last integer in the text.
    """
    n = len(choices)
    text = _clean(prediction)

    # Last non-empty (cleaned) line.
    last_line = ""
    for raw in prediction.splitlines():
        cleaned = _clean(raw)
        if cleaned:
            last_line = cleaned

    # --- 1. Answer-cue regex (whole text, last in-bounds match wins) ---
    cue_idx: int | None = None
    for m in _ANSWER_CUE_RE.finditer(text):
        idx = ord(m.group(1).upper()) - ord("A")
        if 0 <= idx < n:
            cue_idx = idx
    if cue_idx is not None:
        return cue_idx

    # --- 2. Leading single-letter token on the last non-empty line ---
    m = _LEADING_TOKEN_RE.match(last_line)
    if m:
        idx = ord(m.group(1).upper()) - ord("A")
        if 0 <= idx < n:
            return idx

    # --- 3. Standalone UPPERCASE A–D on the last non-empty line (last wins) ---
    upper_idx: int | None = None
    for m in _UPPER_AD_RE.finditer(last_line):
        idx = ord(m.group(1)) - ord("A")
        if 0 <= idx < n:
            upper_idx = idx
    if upper_idx is not None:
        return upper_idx

    # --- 4. Full choice-text substring (longest match to avoid false positives) ---
    best_idx: int | None = None
    best_len = 0
    text_lower = text.lower()
    for i, choice in enumerate(choices):
        c = choice.lower().strip()
        if c and c in text_lower and len(c) > best_len:
            best_len = len(c)
            best_idx = i
    if best_idx is not None:
        return best_idx

    # --- 5. Bare integer index (last integer) ---
    int_matches = re.findall(r"\b(\d+)\b", text)
    if int_matches:
        idx = int(int_matches[-1])
        if 0 <= idx < n:
            return idx

    return None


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
