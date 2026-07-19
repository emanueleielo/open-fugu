"""Benchmark loaders — download from official sources, normalize to `Problem`.

We do NOT ship the raw data. Each loader pulls from Hugging Face at runtime and
maps the source schema onto the unified `Problem`. Gated datasets (GPQA, some
LiveCodeBench versions) require the user to accept terms / set HF_TOKEN first.

Each loader returns list[Problem]. Register new sources in LOADERS.
"""
from __future__ import annotations

import base64
import io
import json
import pickle
import random
import zlib
from collections.abc import Callable

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from open_fugu.data.schema import Problem, VerifyType


def load_math500(limit: int | None = None) -> list[Problem]:
    """MATH-500: 500 competition math problems with short-form answers."""
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    out = []
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        out.append(
            Problem(
                id=f"math500/{i}",
                source="math500",
                domain="math",
                question=row["problem"],
                verify_type=VerifyType.MATH,
                answer=str(row["answer"]),
                metadata={"level": row.get("level"), "subject": row.get("subject")},
            )
        )
    return out


def load_mmlu(limit: int | None = None) -> list[Problem]:
    """MMLU: 4-way multiple-choice across 57 subjects (test split).

    MMLU is largely saturated; `TIGER-Lab/MMLU-Pro` is the recommended upgrade.
    We keep `cais/mmlu` as the default for now.
    """
    ds = load_dataset("cais/mmlu", "all", split="test")
    out = []
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        out.append(
            Problem(
                id=f"mmlu/{i}",
                source="mmlu",
                domain="knowledge",
                question=row["question"],
                verify_type=VerifyType.MCQ,
                choices=list(row["choices"]),
                answer=str(row["answer"]),  # integer index as string
                metadata={"subject": row.get("subject")},
            )
        )
    return out


def load_gpqa_diamond(limit: int | None = None) -> list[Problem]:
    """GPQA-Diamond: 198 graduate-level MCQ (gated — needs HF_TOKEN + accepted terms)."""
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    out = []
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        # Deterministic per-problem shuffle: seed from the stable string id so
        # gold-index distribution spreads across 0-3 and is reproducible across runs.
        raw = [
            row["Correct Answer"],
            row["Incorrect Answer 1"],
            row["Incorrect Answer 2"],
            row["Incorrect Answer 3"],
        ]
        order = list(range(4))
        rng = random.Random(f"gpqa/{i}")
        rng.shuffle(order)
        choices = [raw[j] for j in order]
        answer = str(order.index(0))  # new position of the originally-correct choice
        out.append(
            Problem(
                id=f"gpqa/{i}",
                source="gpqa_diamond",
                domain="knowledge",
                question=row["Question"],
                verify_type=VerifyType.MCQ,
                choices=choices,
                answer=answer,
                metadata={"subdomain": row.get("Subdomain")},
            )
        )
    return out


class _DataOnlyUnpickler(pickle.Unpickler):
    """Unpickler that refuses every global, so only plain data can be loaded.

    The LiveCodeBench private-test blobs are downloaded from the Hub at runtime;
    a regular ``pickle.loads`` on them would execute arbitrary code if the dataset
    (or the download path) were ever tampered with. The legitimate payload is a
    JSON string, which needs no globals at all.
    """

    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError(
            f"refusing to load global {module}.{name} from a dataset pickle"
        )


def _lcb_test_cases(raw: str) -> list[dict]:
    """Decode a LiveCodeBench test-case blob into [{"input","output","testtype"}, ...].

    Public cases are plain JSON strings. Private cases are base64 + zlib + pickle
    compressed and unpickle to a JSON *string* that needs a second json.loads.
    The pickle is loaded with :class:`_DataOnlyUnpickler` (no globals, so no code
    execution).
    """
    if not raw:
        return []
    try:
        decoded = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        blob = zlib.decompress(base64.b64decode(raw.encode("utf-8")))
        decoded = _DataOnlyUnpickler(io.BytesIO(blob)).load()
    if isinstance(decoded, str):
        decoded = json.loads(decoded)
    return decoded


# LiveCodeBench releases are cumulative jsonl shards (one per temporal window).
# datasets>=4 dropped loading-script support, so we load the shards directly
# instead of passing version_tag to a remote script. Mirrors the repo's mapping.
_LCB_FILES = {
    "release_v1": ["test.jsonl"],
    "release_v2": ["test.jsonl", "test2.jsonl"],
    "release_v3": ["test.jsonl", "test2.jsonl", "test3.jsonl"],
    "release_v4": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl"],
    "release_v5": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl"],
    "release_v6": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"],
}


def load_livecodebench(version: str = "release_v6", limit: int | None = None) -> list[Problem]:
    """LiveCodeBench code generation (contamination-free competitive programming).

    `version` is a cumulative temporal release window (release_v1..release_v6).
    Public + private test cases are merged into `tests`. The repo still ships a
    loading script (rejected by datasets>=4), so we download the raw jsonl shards
    directly. Shards are large (release_v6 is ~4 GB); use `limit` for smoke tests.
    """
    files = _LCB_FILES.get(version)
    if files is None:
        raise ValueError(f"unknown LiveCodeBench version '{version}'. Known: {sorted(_LCB_FILES)}")
    out: list[Problem] = []
    for fname in files:
        path = hf_hub_download(
            "livecodebench/code_generation_lite", fname, repo_type="dataset"
        )
        with open(path, encoding="utf-8") as f:
            for line in f:
                if limit and len(out) >= limit:
                    return out
                row = json.loads(line)
                tests = _lcb_test_cases(row["public_test_cases"]) + _lcb_test_cases(
                    row["private_test_cases"]
                )
                out.append(
                    Problem(
                        id=f"livecodebench/{row['question_id']}",
                        source="livecodebench",
                        domain="code",
                        question=row["question_content"],
                        verify_type=VerifyType.CODE,
                        tests=tests,
                        metadata={
                            "starter_code": row.get("starter_code"),
                            "platform": row.get("platform"),
                            "difficulty": row.get("difficulty"),
                            "question_title": row.get("question_title"),
                        },
                    )
                )
    return out


def load_rlpr(limit: int | None = None) -> list[Problem]:
    """RLPR-Train: 77k free-form general-reasoning prompts with reference answers.

    From "RLPR: Extrapolating RLVR to General Domains without Verifiers". The
    question lives in the user turn of `prompt`; the gold answer in
    `reward_model.ground_truth`. License: Apache-2.0.
    """
    ds = load_dataset("openbmb/RLPR-Train-Dataset", split="train")
    out = []
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        # `prompt` is a list of chat messages; the question is the user turn.
        prompt = row["prompt"]
        question = next(
            (m["content"] for m in prompt if m.get("role") == "user"),
            prompt[-1]["content"],
        )
        out.append(
            Problem(
                id=f"rlpr/{i}",
                source="rlpr",
                domain="reasoning",
                question=question,
                # free-form reference-answer equivalence is closest to MATH verify
                verify_type=VerifyType.MATH,
                answer=str(row["reward_model"]["ground_truth"]),
                metadata={
                    "data_source": row.get("data_source"),
                    "ability": row.get("ability"),
                    "extra_info": row.get("extra_info"),
                },
            )
        )
    return out


def load_aime(limit: int | None = None) -> list[Problem]:
    """AIME 2025: 30 competition problems with short integer answers."""
    ds = load_dataset("MathArena/aime_2025", split="train")
    out = []
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        out.append(
            Problem(
                id=f"aime/{row['problem_idx']}",
                source="aime",
                domain="math",
                question=row["problem"],
                verify_type=VerifyType.MATH,
                answer=str(row["answer"]),
                metadata={"problem_type": row.get("problem_type")},
            )
        )
    return out


def load_bigcodebench(limit: int | None = None) -> list[Problem]:
    """BigCodeBench: function-level code generation with unittest harnesses.

    The `test` field is a unittest harness string (not input/output pairs), so we
    store it under `tests=[{"harness": ...}]` for the sandbox to run against the
    generated solution. `entry_point` / prompts go in metadata.
    """
    ds = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    out = []
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        out.append(
            Problem(
                id=f"bigcodebench/{row['task_id']}",
                source="bigcodebench",
                domain="code",
                question=row["instruct_prompt"],
                verify_type=VerifyType.CODE,
                tests=[{"harness": row["test"]}],
                metadata={
                    "entry_point": row.get("entry_point"),
                    "complete_prompt": row.get("complete_prompt"),
                    "code_prompt": row.get("code_prompt"),
                    "canonical_solution": row.get("canonical_solution"),
                    "libs": row.get("libs"),
                },
            )
        )
    return out


# source name -> loader.
LOADERS: dict[str, Callable[..., list[Problem]]] = {
    "math500": load_math500,
    "mmlu": load_mmlu,
    "gpqa_diamond": load_gpqa_diamond,
    "livecodebench": load_livecodebench,
    "rlpr": load_rlpr,
    "aime": load_aime,
    "bigcodebench": load_bigcodebench,
}


def load(source: str, limit: int | None = None) -> list[Problem]:
    if source not in LOADERS:
        raise KeyError(f"unknown source '{source}'. Known: {sorted(LOADERS)}")
    return LOADERS[source](limit=limit)
