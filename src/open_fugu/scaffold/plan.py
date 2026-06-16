"""Parse and validate the Conductor's raw output into a typed Plan.

The Conductor emits three parallel Python list assignments (possibly inside a
```python fence and/or surrounded by prose).  We extract them with a regex,
parse each RHS with ast.literal_eval (never eval/exec), then validate the
structure before wrapping into immutable dataclasses.

Return value of parse_plan: Plan on success, None on any error — the training
loop treats None as reward 0.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Step:
    """A single subtask in an agentic workflow plan."""
    subtask: str
    model: int
    access: tuple[int, ...]


@dataclass(frozen=True)
class Plan:
    """An ordered sequence of Steps produced by the Conductor."""
    steps: tuple[Step, ...]

    def __len__(self) -> int:
        return len(self.steps)

    def model_ids(self) -> tuple[int, ...]:
        """Ordered model indices for every step."""
        return tuple(s.model for s in self.steps)

    def is_recursive(self, n_models: int) -> bool:
        """True if any step delegates back to the Conductor (index == n_models)."""
        return any(s.model == n_models for s in self.steps)


# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------

# Matches a Python list literal (possibly multi-line) assigned to a name.
# Group 1 = variable name, group 2 = the raw list literal text.
_ASSIGN_RE = re.compile(
    r"(\w+)\s*=\s*(\[(?:[^\[\]]|\[(?:[^\[\]]|\[[^\[\]]*\])*\])*\])",
    re.DOTALL,
)


def _extract_assignments(text: str) -> dict[str, list]:
    """Return a dict of name → evaluated list for every list-assignment in text.

    Only processes names we care about; skips anything ast.literal_eval can't
    handle.  Returns only those entries where the value is actually a list.
    """
    targets = {"subtasks", "model_id", "access_list"}
    found: dict[str, list] = {}
    for m in _ASSIGN_RE.finditer(text):
        name = m.group(1)
        if name not in targets:
            continue
        try:
            value = ast.literal_eval(m.group(2))
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, list):
            found[name] = value
    return found


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate(
    subtasks: list,
    model_id: list,
    access_list: list,
    n_models: int | None,
) -> str | None:
    """Return an error string if invalid, else None (meaning valid)."""
    n = len(subtasks)
    if n == 0:
        return "empty plan"
    if len(model_id) != n or len(access_list) != n:
        return "mismatched list lengths"

    # Check subtasks: non-empty strings.
    for i, s in enumerate(subtasks):
        if not isinstance(s, str) or not s.strip():
            return f"subtasks[{i}] is not a non-empty string"

    # Check model_id: ints ≥ 0; if n_models given, ≤ n_models (inclusive,
    # because n_models itself is the RECURSE sentinel).
    for i, m in enumerate(model_id):
        if not isinstance(m, int):
            return f"model_id[{i}] is not an int"
        if m < 0:
            return f"model_id[{i}] is negative"
        if n_models is not None and m > n_models:
            return f"model_id[{i}]={m} out of range (max={n_models})"

    # Check access_list: each entry is a list of ints referencing earlier steps
    # only, with no duplicates.
    for i, acc in enumerate(access_list):
        if not isinstance(acc, list):
            return f"access_list[{i}] is not a list"
        seen: set[int] = set()
        for j in acc:
            if not isinstance(j, int):
                return f"access_list[{i}] contains non-int"
            if j < 0 or j >= i:
                return f"access_list[{i}] has invalid ref {j} (must be 0 <= j < {i})"
            if j in seen:
                return f"access_list[{i}] has duplicate ref {j}"
            seen.add(j)

    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_plan(text: str, n_models: int | None = None) -> Plan | None:
    """Parse and validate the Conductor's raw output.

    Extracts the three list assignments (subtasks, model_id, access_list) from
    *text* — which may contain prose, markdown fences, or be just the
    assignments themselves.  Uses ast.literal_eval for safety (no eval/exec).

    Returns a Plan on success, or None if the text is malformed or fails
    validation.  n_models, when given, bounds model indices to [0, n_models]
    where n_models itself is the RECURSE sentinel.
    """
    if not text or not text.strip():
        return None

    # Strip a ```python ... ``` fence if present, to simplify multi-line list
    # matching (the regex can still find assignments in prose, but extracting
    # the fence body first avoids edge-cases with backticks inside literals).
    fence_match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    search_text = fence_match.group(1) if fence_match else text

    assignments = _extract_assignments(search_text)

    # If not found inside a fence, try the full text (handles inline fences or
    # plain assignment blocks).
    if not all(k in assignments for k in ("subtasks", "model_id", "access_list")):
        assignments = _extract_assignments(text)

    subtasks = assignments.get("subtasks")
    model_id = assignments.get("model_id")
    access_list = assignments.get("access_list")

    if subtasks is None or model_id is None or access_list is None:
        return None

    error = _validate(subtasks, model_id, access_list, n_models)
    if error:
        return None

    steps = tuple(
        Step(
            subtask=subtasks[i],
            model=model_id[i],
            access=tuple(access_list[i]),
        )
        for i in range(len(subtasks))
    )
    return Plan(steps=steps)
