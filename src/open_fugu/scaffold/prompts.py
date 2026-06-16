"""Conductor system prompt and few-shot examples.

The Conductor is a coordinator that reads a problem and emits an agentic
workflow as three parallel Python lists: subtasks, model_id, access_list.
Models are referred to ONLY by ordinal index to avoid name-bias in RL training.

Public API
----------
build_system_prompt(n_models, max_steps, allow_recursion) -> str
    Returns the Conductor system prompt string.

FEW_SHOT : list[dict]
    Four balanced examples (math, code, knowledge-MCQ, general-reasoning).
    Each dict has keys: "domain", "problem", "answer" (the raw 3-list block).

build_few_shot() -> str
    Renders FEW_SHOT into a formatted string block.

build_conductor_prompt(problem, n_models, max_steps, allow_recursion) -> str
    Convenience: returns (system_prompt, user_message) as a 2-tuple.
    Feed system_prompt as the system turn and user_message as the human turn
    when calling the chat model.
"""
from __future__ import annotations

from textwrap import dedent


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

def build_system_prompt(
    n_models: int,
    max_steps: int = 5,
    allow_recursion: bool = True,
) -> str:
    """Return the Conductor system prompt.

    Parameters
    ----------
    n_models:
        Number of models in the pool. They are referred to as Model 0 …
        Model {n_models-1}. No provider names or model identities are exposed.
    max_steps:
        Maximum number of subtasks allowed in one plan (default 5).
    allow_recursion:
        If True, index {n_models} is the RECURSE sentinel: the subtask is
        handed back to the Conductor to decompose further.
    """
    recurse_index = n_models
    max_model_index = recurse_index if allow_recursion else n_models - 1
    model_id_note = (
        f"0–{n_models - 1}, or {recurse_index} to recurse"
        if allow_recursion
        else f"0–{n_models - 1}"
    )

    recursion_para = (
        "\n"
        f"**Recursion:** If a subtask is too complex for a single model, assign\n"
        f"model_id = {recurse_index} (one past the last model). The Conductor will\n"
        f"decompose that subtask recursively. Use sparingly — only for genuinely\n"
        f"hard subtasks that benefit from further decomposition."
        if allow_recursion
        else ""
    )

    lines = [
        "You are the **Conductor**, a coordinator that breaks a problem into a",
        "minimal agentic workflow and routes each subtask to the best available model.",
        "",
        "## Models available",
        f"There are {n_models} models in the pool, referred to ONLY by their ordinal",
        f"index: **Model 0, Model 1, … Model {n_models - 1}**.",
        "You have no information about their identities — choose indices based on",
        "your reasoning about which slot is best suited for each subtask.",
        recursion_para,
        "",
        "## Output format (STRICT)",
        "Respond with a single ```python block containing exactly three list",
        "assignments and nothing else. No prose, no comments, no extra variables.",
        "",
        "```python",
        "subtasks = [...]      # list[str]  — instruction for each step",
        f"model_id = [...]      # list[int]  — model index ({model_id_note})",
        "access_list = [...]   # list[list[int]] — earlier step indices whose output feeds this step",
        "```",
        "",
        "## Constraints",
        f"1. All three lists must have the **same length** N, where 1 ≤ N ≤ {max_steps}.",
        f"2. `model_id[i]` must be an integer in [0, {max_model_index}].",
        "3. `access_list[i]` may only reference **earlier** steps: every element j",
        "   must satisfy 0 ≤ j < i. Use [] if a step needs no prior output.",
        "4. No duplicate indices within a single access_list entry.",
        "5. Use the **minimum** number of steps — do not pad with unnecessary steps.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Few-shot examples
# ---------------------------------------------------------------------------

# Each example: domain (str), problem (str), answer (str — the raw python block).
# Four domains: math, code, knowledge-MCQ, general-reasoning.
# Variety: single-step, multi-step with access, one using recursion.

FEW_SHOT: list[dict] = [
    {
        "domain": "math",
        "problem": (
            "A train travels 240 km at 80 km/h, then 150 km at 50 km/h. "
            "What is the total travel time in hours, and what is the average speed "
            "for the whole journey?"
        ),
        "answer": dedent("""\
            ```python
            subtasks = [
                "Calculate the time for the first leg: 240 km at 80 km/h.",
                "Calculate the time for the second leg: 150 km at 50 km/h.",
                "Compute total time (sum of steps 0 and 1) and average speed (390 km / total time). Return both values.",
            ]
            model_id = [1, 1, 0]
            access_list = [[], [], [0, 1]]
            ```"""),
    },
    {
        "domain": "code",
        "problem": (
            "Write a Python function `most_frequent(lst)` that returns the element "
            "appearing most often in a list. If there is a tie, return the one that "
            "appears first. Then write two unit tests for it."
        ),
        "answer": dedent("""\
            ```python
            subtasks = [
                "Implement the Python function most_frequent(lst) that returns the element with the highest frequency, breaking ties by first appearance.",
                "Write two pytest-style unit tests for most_frequent: one with a clear winner and one with a tie resolved by first appearance.",
            ]
            model_id = [3, 2]
            access_list = [[], [0]]
            ```"""),
    },
    {
        "domain": "knowledge-mcq",
        "problem": (
            "Which of the following best describes the role of the mitochondria?\n"
            "A) Protein synthesis\n"
            "B) ATP production via oxidative phosphorylation\n"
            "C) DNA replication\n"
            "D) Lipid storage\n"
            "Select the correct answer and explain why the others are wrong."
        ),
        "answer": dedent("""\
            ```python
            subtasks = [
                "Identify the correct answer to the mitochondria MCQ and write a concise explanation of why B is correct and why A, C, D are incorrect.",
            ]
            model_id = [5]
            access_list = [[]]
            ```"""),
    },
    {
        "domain": "general-reasoning",
        "problem": (
            "Design and implement a complete end-to-end solution for a ride-sharing "
            "dispatch system: define the data model, implement the matching algorithm "
            "that assigns the nearest available driver to each incoming ride request "
            "using a priority queue, handle edge cases (no drivers available, "
            "concurrent requests), and write integration tests covering all edge cases."
        ),
        "answer": dedent("""\
            ```python
            subtasks = [
                "Define the data model: Driver, RideRequest, and DispatchSystem dataclasses with all required fields and type hints.",
                "Implement the full matching algorithm and edge-case handling. This subtask is complex — decompose further.",
                "Write integration tests for the dispatch system from step 0 and step 1, covering: happy path, no drivers available, and concurrent requests.",
            ]
            model_id = [2, 8, 4]
            access_list = [[], [0], [0, 1]]
            ```"""),
    },
]


def build_few_shot() -> str:
    """Render FEW_SHOT into a formatted string for inclusion in prompts."""
    parts: list[str] = ["## Examples\n"]
    for i, ex in enumerate(FEW_SHOT, start=1):
        parts.append(
            f"### Example {i} ({ex['domain']})\n"
            f"**Problem:** {ex['problem']}\n\n"
            f"**Output:**\n{ex['answer']}\n"
        )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Convenience assembler
# ---------------------------------------------------------------------------

def build_conductor_prompt(
    problem: str,
    n_models: int,
    max_steps: int = 5,
    allow_recursion: bool = True,
) -> tuple[str, str]:
    """Assemble all pieces into (system_prompt, user_message).

    Feed *system_prompt* as the system turn and *user_message* as the human
    turn when calling the chat model.  The few-shot examples are appended to
    the system prompt so they remain constant across conversations and can be
    cached by the provider.

    Parameters
    ----------
    problem:
        The raw problem text the Conductor should decompose.
    n_models, max_steps, allow_recursion:
        Forwarded to build_system_prompt.
    """
    system_prompt = build_system_prompt(n_models, max_steps, allow_recursion)
    few_shot = build_few_shot()
    full_system = f"{system_prompt}\n\n{few_shot}"
    user_message = f"**Problem:** {problem}"
    return full_system, user_message
