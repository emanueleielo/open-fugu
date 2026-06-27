# Contributing to open-fugu

open-fugu is an independent, Apache-2.0 licensed reimplementation of Sakana AI's
TRINITY and Conductor methods on LangChain/LangGraph. Contributions are welcome.

---

## Dev setup

```bash
# Core + test + lint — runs on macOS, no GPU required
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # installs pytest + ruff alongside the core deps

# TRINITY training/eval also needs torch, transformers, cma, etc.
# Install this on a GPU box (RunPod); do NOT install locally on macOS unless you need it.
pip install -e ".[train]"
```

Copy `.env.example` to `.env` and add your `OPENROUTER_API_KEY` (and any optional
direct provider keys). The offline suite needs no API keys at all.

---

## Running tests

```bash
# Full offline suite (~68 tests) — no API keys, no network, no GPU
FUGU_MOCK=1 pytest

# All tests (torch-dependent tests skip automatically without [train] installed)
pytest
```

The 4 torch-dependent test files use `pytest.importorskip("torch")` and silently
skip if the `[train]` extra is not installed — you never need to install torch just
to run CI.

---

## Lint

```bash
ruff check .
```

Line length is 100 (set in `pyproject.toml`). No auto-format is enforced; `ruff`
is the sole linter.

---

## Quick smoke

Both commands are fully offline (mock seams, zero API keys, zero spend):

```bash
fugu --self-test   # offline smoke of both coordinators
fugu --demo        # offline demo on a toy problem
```

These are the same checks run in CI.

---

## Design invariants

Every contribution must preserve these. They are load-bearing, not style:

1. **All LLM I/O goes through LangChain.** No raw provider SDK calls
   (`anthropic`, `openai`, `google.generativeai`, etc.) anywhere under `src/`.
   All LLM objects are `BaseChatModel` instances from `langchain-*`.

2. **Both coordinators are LangGraph graphs.** They must return `str` and accept
   a `CostLedger`. Replacing either graph with a plain function call breaks the
   stateful-cycle semantics TRINITY and Conductor require.

3. **Every non-obvious constant carries a provenance tag.** Use `[CODE]` for values
   derived from the source architecture, `[EXEC]` for experimentally confirmed
   values, `[DATA]` for dataset-derived values, and `[INFER]` for plausible
   guesses. Omitting the tag on a new constant is a review blocker.

---

## Good first issues

These are concrete, self-contained tasks inferred from the current codebase:

- **Add a worker to the pool.** `src/open_fugu/pool.py` defines the 4-model
  `POOL` list with pricing and OpenRouter model IDs. Add a fifth model from a
  different family (e.g. a Gemma or Phi variant), verify it routes correctly
  under `FUGU_MOCK=1`, and document its price and probe accuracy in the `note`
  field.

- **Add a new eval source loader.** `src/open_fugu/data/loaders.py` loads
  GPQA-Diamond, LiveCodeBench, BigCodeBench, and AIME. Wire up a new benchmark
  (e.g. MATH-500, MMLU-Pro, HumanEval) following the existing `Problem` schema
  in `data/schema.py`.

- **Improve a parser's robustness.** `sandbox.extract_code` handles markdown
  fences well but struggles with models that emit bare code inside `<code>` tags
  or indented blocks. Extend the regex/logic and add test cases in `tests/`.

- **Add a coordinator trace pretty-printer to the CLI.** `fugu route` and
  `fugu conduct` return only the final answer string. Add a `--trace` flag that
  pretty-prints the per-turn routing decisions (worker selected, role assigned,
  token spend) from the `CostLedger`.

- **Write a docs example.** `examples/` currently has scripts but no standalone
  walkthrough. Add a short, runnable example (offline, `FUGU_MOCK=1`) showing
  how to call `run_coordinator` programmatically and inspect the returned answer.

- **Add a `viz` command to the CLI.** `scripts/plot_eval.py` generates a
  summary chart from a Phase-8 eval run (requires the `[viz]` extra). Expose
  it as `fugu plot <eval_results.json>` so it doesn't require knowing the
  script path.

---

## Submitting a PR

- Open an issue first for anything non-trivial.
- Keep PRs focused; one logical change per PR.
- `ruff check .` and `FUGU_MOCK=1 pytest` must both pass before requesting review.
- If you add a new constant, tag it with the appropriate provenance marker.
