"""Unified problem record shared across all benchmarks.

Every loader normalizes its source into `Problem`, so training/eval/verifiers
see one schema regardless of domain. Raw datasets are NEVER redistributed —
loaders only download from official sources at runtime.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class VerifyType(str, Enum):
    MATH = "math"   # symbolic / numeric equivalence
    MCQ = "mcq"     # exact match against a choice label
    CODE = "code"   # run hidden tests in a sandbox


class Problem(BaseModel):
    id: str                                   # globally unique: "<source>/<n>"
    source: str                               # e.g. "math500", "mmlu", "livecodebench"
    domain: str                               # "math" | "knowledge" | "code" | ...
    question: str
    verify_type: VerifyType
    answer: str | None = None                 # gold answer (math/mcq)
    choices: list[str] | None = None          # for MCQ
    tests: list[dict] | None = None           # for code: [{"input":..,"output":..}, ...]
    metadata: dict = Field(default_factory=dict)

    def as_prompt(self) -> str:
        """Text shown to a model: the question, plus lettered options for MCQ.

        For MCQ this appends `A) … B) …` and asks for a single letter so the
        model can actually see the choices (otherwise it answers blind). For
        non-MCQ it is just the question. Used everywhere a problem is sent to a
        model (eval worker + coordinator paths, training fitness).
        """
        if self.verify_type is VerifyType.MCQ and self.choices:
            letters = [chr(ord("A") + i) for i in range(len(self.choices))]
            options = "\n".join(f"{ltr}) {choice}" for ltr, choice in zip(letters, self.choices))
            return (
                f"{self.question}\n\n{options}\n\n"
                "Answer with the single letter of the correct option."
            )
        return self.question


class Split(BaseModel):
    """A named collection of problems (train / heldout)."""

    name: str
    problems: list[Problem]

    def __len__(self) -> int:
        return len(self.problems)

    def by_domain(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for p in self.problems:
            counts[p.domain] = counts.get(p.domain, 0) + 1
        return counts
