# open-fugu: Deviations from the Papers and Reference

Each entry states what the paper or reference implementation does, what
open-fugu does, and why.  These are engineering deltas — not wins or losses.

Provenance tags: `[CODE]` = verified in source, `[EXEC]` = observed at runtime,
`[DATA]` = from a log or data file, `[INFER]` = reasoned from indirect evidence.

Reference: arXiv:2512.04695 (TRINITY / Fugu papers), Sakana's released artifacts
(`es_log.json`, author code), and the public checkpoint-verified reverse-engineering of Fugu.

---

## 1. SVF applied to 7 matrices, not 9

| | Detail |
|---|---|
| **Paper / reference** | SVF on 9 matrices: `embed_tokens` + the 7 layer[−2] weight matrices (q/k/v/o/gate/up/down) + `lm_head` = 9 × 1024 = 9216 per-singular-value offsets. |
| **open-fugu** | SVF on the **7 layer[−2] matrices only** (7168 offsets). `embed_tokens` and `lm_head` are excluded. See `_SVF_TARGETS` in `src/open_fugu/scaffold/trinity_head.py`. [CODE] |
| **Why** | **`embed_tokens`**: its SVD factors U and Vᵀ for a (vocab ≈ 151,936 × 1024) embedding require approximately 2.5 GB of buffer storage per coordinator replica. CMA-ES evaluates a population of ~32 candidates, each on its own coordinator replica; that memory footprint is intractable. **`lm_head`**: a no-op for routing. The coordinator reads the backbone's penultimate hidden state directly and never invokes `lm_head`; the head decision is `W_head @ h[-2]`, not a function of `lm_head`'s output. In Qwen3-0.6B, `lm_head` is weight-tied to `embed_tokens`, so applying SVF to it would address the same weight matrix anyway. The 7 layer[−2] matrices are exactly the weights that shape the penultimate hidden state the head reads — they are the tractable and functionally relevant subset. [CODE] |

---

## 2. Cheap open-weight pool, not frontier models

| | Detail |
|---|---|
| **Paper / reference** | The TRINITY and Fugu papers use frontier model pools (e.g., commercial closed models) for training and evaluation. |
| **open-fugu** | A 4-model pool of open-weight models served via OpenRouter: `openai/gpt-oss-20b`, `mistralai/mistral-small-24b-instruct-2501`, `meta-llama/llama-3.3-70b-instruct`, `openai/gpt-oss-120b`. Selected by greedy marginal oracle on probe results. See `src/open_fugu/pool.py`. [CODE, DATA] |
| **Why** | Affordability and reproducibility. The goal is a method demonstration replicable at reasonable cost, not a SOTA result. An affordable open pool is a different regime from the papers' frontier pools; no accuracy comparison between the two is claimed or implied. |

---

## 3. The `w_turn` sign and normalization are exposed as knobs

| | Detail |
|---|---|
| **Paper / reference** | The released `es_log.json` records `w_turn = +0.10` [DATA]. The public reverse-engineering of Fugu flags both the sign and the normalization as uncertain: `[INFER]`. |
| **open-fugu** | `w_turn` defaults to `+0.10` (matching the reference value) but is fully configurable via the `FUGU_W_TURN` environment variable or the `w_turn` argument to `train_trinity`. The normalization divisor is similarly exposed as `turn_norm` / `FUGU_TURN_NORM`. Negative values are accepted. See `src/open_fugu/training/trinity_fitness.py`. [CODE] |
| **Why** | With `w_turn = +0.10` (positive), the turn term rewards longer trajectories: training data showed `T̄` rising from 2.23 to 3.91 across generations while verifier usage fell from 678 to 320 calls — the policy learns to keep taking turns and early-accept is suppressed. A negative `w_turn` penalizes longer runs instead, restoring incentive for the verifier to terminate early. Since the paper's ground-truth sign is not publicly released and the reference flags it as `[INFER]`, exposing this as a knob is more honest than hardcoding either choice. See RESULTS.md §3 for the empirical data point on our replica. [EXEC] |

---

## 4. Cold-verifier handling: faithful `terminate` default, optional `reroute`

| | Detail |
|---|---|
| **Paper / reference** | The checkpoint-verified `step_trinity` terminates the run when a verifier is chosen before any solver has answered, producing an empty final answer (reward 0). This is the signal that teaches the policy not to verify before there is anything to verify. |
| **Reference deviation** | The reverse-engineered reference documents an explicit deviation: re-routing the cold verifier to a worker instead of terminating. |
| **open-fugu** | The faithful `terminate` behavior is the default. The `reroute` variant is selectable via `cold_verifier="reroute"` (argument to `run_trinity`) or `FUGU_COLD_VERIFIER=reroute` (environment variable). See `src/open_fugu/scaffold/trinity_loop.py`. [CODE] |
| **Why** | Faithfulness is the primary goal; the `reroute` option exists for A/B comparison with that documented deviation, not as the recommended setting. |

---

## 5. The Conductor planner is prompted, not GRPO-trained

| | Detail |
|---|---|
| **Paper / reference** | The Fugu paper trains a ~7B coordinator model with GRPO (Group Relative Policy Optimization) to emit agentic workflow plans. The paper reports performance numbers for this trained planner. |
| **open-fugu** | The Conductor planner is a capable instruct model (default `openai/gpt-oss-120b`) prompted with a system description of the plan format and four few-shot examples. No GRPO training is performed. See `src/open_fugu/scaffold/conductor.py` and `src/open_fugu/scaffold/prompts.py`. [CODE] |
| **Why** | GRPO training of a 7B planner is explicitly out of scope: it requires a separate reinforcement learning setup, significant compute, and a reward model. The prompted planner reproduces the **mechanism** (decompose → assign → selective context routing → bounded recursion) without reproducing the paper's trained-model numbers. The `conductor.py` module docstring states this caveat. |

---

## 6. OpenRouter via `ChatOpenAI(base_url=...)`, not a `ChatOpenRouter` wrapper

| | Detail |
|---|---|
| **Alternative** | The `langchain-openrouter` community package provides a `ChatOpenRouter` wrapper class specifically for OpenRouter. |
| **open-fugu** | OpenRouter is accessed via `ChatOpenAI(base_url="https://openrouter.ai/api/v1", ...)`. `ChatOpenRouter` is not used. See `src/open_fugu/workers/client.py`, the comment in `build_chat_model`. [CODE] |
| **Why** | As stated in the `build_chat_model` comment: `ChatOpenRouter` ignores the `timeout` parameter and has its own retry/backoff logic that hangs for minutes on a slow or 429-returning provider. `ChatOpenAI` respects the real request timeout (90 s, configurable), so a stuck call fails fast and is handled by the circuit breaker rather than stalling a concurrent training run indefinitely. It also reports `usage_metadata` for cost tracking. [CODE] |

---

## 7. RLPR dropped as a training data source

| | Detail |
|---|---|
| **Paper / reference** | The TRINITY paper uses a multi-domain training mix including free-form general-reasoning problems. RLPR-Train (77k prompts, `openbmb/RLPR-Train-Dataset`) is a natural candidate for this slot. The loader is implemented in `src/open_fugu/data/loaders.py::load_rlpr`. |
| **open-fugu** | The training data build uses a **3-domain mix**: math (MATH-500), code (LiveCodeBench), and knowledge (MMLU). RLPR is excluded from the default sources. See `src/open_fugu/data/build.py`, `_DEFAULT_SOURCES`. [CODE] |
| **Why** | RLPR contains free-form general-reasoning problems that are not rule-verifiable. The training reward is binary (correct / incorrect), evaluated by a deterministic rule-based verifier. Free-form answers require a judge model to score, which is not present in the training loop. Including RLPR without a judge would produce unreliable reward signal. The comment in `data/build.py` states: "RLPR dropped: free-form not rule-verifiable". [CODE] |
