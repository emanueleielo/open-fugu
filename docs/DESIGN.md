# open-fugu: Design & Internals

A factual description of the system as implemented.  Every claim below is grounded
in the code cited; provenance tags follow the repository convention:
`[CODE]` = verified in source, `[EXEC]` = observed at runtime, `[DATA]` = from
a log or data file, `[INFER]` = reasoned from indirect evidence.

---

## 1. Overview

open-fugu implements two coordinators from the TRINITY / Fugu papers
(arXiv:2512.04695) as independent LangGraph workflows that share a common worker
layer:

| Coordinator | Graph shape | Needs torch? |
|-------------|-------------|--------------|
| **TRINITY** | cyclic self-loop | yes (`[train]` extra + checkpoint) |
| **Conductor** | sequential steps, bounded recursion | no (API key only) |

Both coordinators accept a `CostLedger` for spend accounting, expose injectable
`decide_fn` / `worker_fn` / `conductor_fn` seams so the full graph can be driven
in unit tests with zero network calls, and return a plain `str` (the final answer).
`runtime.run_coordinator` is the single dispatcher used by the CLI and the serve
endpoint. [CODE]

---

## 2. The shared worker layer

### 2.1 Pool (`pool.py`)

`POOL` is a list of `WorkerSpec` objects — four models selected by greedy marginal
oracle on probe results (`pool.py` comment, 2026-06-28).  Each spec carries the
OpenRouter model string, optional direct-provider fields, and per-token pricing in
USD. [CODE]

### 2.2 The all-LangChain invariant (`workers/client.py`)

Every LLM call in `src/` flows through `build_chat_model`, which returns one of two
LangChain `BaseChatModel` implementations:

* **OpenRouter path** (always available): `ChatOpenAI(base_url="https://openrouter.ai/api/v1", ...)`.
  This is the production path for all pool workers (all four have `direct_provider=None`).
* **Direct-provider path** (opt-in): `init_chat_model(spec.direct_model, ...)` when
  the provider key and LangChain package are both present.

The returned model is then called via `.invoke(messages)`.  No raw `openai`,
`anthropic`, or `litellm` SDK calls exist in `src/`. [CODE]

### 2.3 The measured path (`workers/cost.py`)

`call_spec(spec, messages, ...)` is the instrumented core:

1. Builds the chat model via `build_chat_model`.
2. Runs `.invoke(messages)` inside `get_usage_metadata_callback()` to capture real
   input/output token counts.
3. Prices the call via `pool.call_cost_usd` (the single pricing source of truth).
4. Returns a `CallRecord` and, if a `CostLedger` is given, appends it.

`call_worker(model_id, prompt, ...)` is a thin wrapper that looks up the
`WorkerSpec` in `POOL_BY_ID`, builds the system + human messages (applying
`apply_no_think` for Qwen3 slots), and delegates to `call_spec`. [CODE]

Both the TRINITY loop and the Conductor planner go through `call_spec` — the
planner is **not** a pool member but rides the identical measured path. [CODE]

---

## 3. TRINITY coordinator

<p align="center"><img src="../assets/trinity-loop.png" width="820"
  alt="TRINITY: a frozen 0.6B head routes (model, role) each turn over a cyclic thinker/worker/verifier loop that stops on a verifier ACCEPT"></p>

### 3.1 The cyclic LangGraph loop (`scaffold/trinity_loop.py`)

```
            ┌──────────────────────────────┐
 START ───> │            step              │ ──> END
            │  (decide → worker → update)  │
            └──────────┬───────────────────┘
                       │  Command(goto="step")  [loop]
                       └──────────────────────────────┘
```

The graph is a `StateGraph(TrinityState)` with a single `step` node.  After each
turn the node emits `Command(goto="step")` to loop, or `Command(goto=END)` to
terminate.  LangGraph's `recursion_limit` (set to 25) is a hard backstop beyond
the `max_turns` counter (default 5). [CODE]

**State** (`TrinityState`):

| Field | Purpose |
|-------|---------|
| `problem` | the original query (O₀) |
| `obs` | evolving router observation O_k: query + accumulated solver `<reference_thought_N>` |
| `last_answer` | most recent solver reply (the candidate answer) |
| `suggestion` | thinker's `<suggestion>` for the next worker/verifier turn |
| `suggested_role` | thinker's `<suggested_role>` override, consumed once |
| `turn` | turns taken so far |
| `final`, `accepted` | output fields |

### 3.2 The router observation O_k

O_k starts as the raw query.  Only a **solver (worker) turn** updates it: after
each solver reply, the solver's `<think>` content is extracted and appended as
`<reference_thought_N>...</reference_thought_N>`.  Thinker and verifier turns do
not modify O_k.

The thinker's influence on subsequent turns flows through the `suggestion` /
`suggested_role` control channel, not through O_k.  (The paper's prose says the
thinker plan is "condensed into O_k"; the checkpoint-verified reference code
achieves this influence through the control channel instead — this implementation
follows the code.) [CODE]

### 3.3 The three roles

**worker / solver** — answers the query.  Its `<think>` block is folded back into
O_k as `<reference_thought_N>`.  A coordinator `suggestion` from the previous
thinker turn is injected into the prompt when present.

**thinker** — does NOT answer.  It emits a control channel:
- `<suggestion>` — injected into the next worker or verifier prompt.
- `<suggested_role>` (solver|verifier) — **overrides** the head's role decision on
  the next turn and is then consumed.  Without this override, the thinker role is
  a dead turn the policy would never learn to select.

**verifier** — checks `last_answer`.  An `ACCEPT` token terminates the loop (final
= last solver answer).  A `REJECT` (or any non-ACCEPT reply) continues the loop.

**Cold verifier** — a verifier chosen before any solver has answered.  Default
behavior (`cold_verifier="terminate"`): terminate the run with an empty final
answer (reward 0 — the signal that teaches the policy not to verify before there is
anything to verify).  The optional `cold_verifier="reroute"` (or
`FUGU_COLD_VERIFIER=reroute`) re-routes the cold verifier to a worker instead —
see DEVIATIONS.md §4. [CODE]

**Termination**: first verifier `ACCEPT`, or `turn >= max_turns`.  Final answer is
`last_answer` (the last solver reply) or `""` if no solver ever ran. [CODE]

### 3.4 The TrinityCoordinator (`scaffold/trinity_head.py`)

The coordinator is a frozen **Qwen3-0.6B** base model with two small trainable
surfaces:

**SVF (Singular Value Fine-tuning)** — applied to the **7 linear weight matrices
of the second-to-last decoder layer** (q/k/v/o/gate/up/down, i.e.
`self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj`,
`mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`).  For each matrix W = U·diag(s)·Vᵀ,
a trainable per-singular-value offset `delta` (init zeros) is learned.  The
effective weight uses energy-preserving renorm:

```
scale    = 1 + delta
s_scaled = s * scale
W_eff    = (U * s_scaled) @ Vᵀ  *  (s.sum() / s_scaled.sum())
```

At `delta=0`: scale=1, renorm=1, W_eff == W exactly (identity init). [CODE]

**Linear head** — `nn.Linear(hidden_size, n_models + 3, bias=False)`, zero-initialized.
Reads the **penultimate-token** hidden state (position `−2` of `last_hidden_state`)
of the backbone, projects to `n_models + 3` logits (model choice + 3 roles:
thinker/worker/verifier). [CODE]

**Input format** — the router conditions on a raw `"role: content"` transcript
(NOT a chat template).  This was verified decisive in the reference: 95% vs 11%
role accuracy. [EXEC]

**`decide(text) -> (model_index, role)`** — argmax over model logits, argmax over
role logits.

**Flat param vector** — `get_params()` / `set_params()` expose all trainable
parameters (SVF delta-vectors in `_SVF_TARGETS` order, then `head.weight`) as a
single 1-D float64 numpy array so CMA-ES can treat the coordinator as a black box.
For a 4-model pool, the vector has N ≈ 14,336 elements. [CODE]

### 3.5 sep-CMA-ES training (`training/trinity_cma.py`, `training/trinity_fitness.py`)

`train_trinity` optimizes the flat parameter vector with separable (diagonal
covariance) CMA-ES via pycma.  Population size defaults to pycma's
`λ = 4 + ⌊3 ln N⌋` (the same formula the released TRINITY run used via
`popsize_override=0`). [CODE, DATA]

The shaped fitness objective (the real sep-CMA-ES target, from `es_log.json`):

```
J(x) = mean_reward  +  w_div · H(agents)  +  w_turn · (T̄ / turn_norm)
```

- `mean_reward` — mean terminal reward over all rollouts (binary R∈{0,1} by default).
- `w_div · H(agents)` — agent-diversity bonus; H is Shannon entropy (nats) of the
  agent-selection distribution pooled across all rollouts. `w_div = 0.15`. [DATA]
- `w_turn · T̄` — turn-count term. `w_turn = 0.10` in the reference;
  sign and normalization are `[INFER]` (see DEVIATIONS.md §3). [DATA/INFER]

CMA-ES minimizes, so the training loop negates J.  Per-generation checkpoints are
written as `.npy` files; the best vector is reloaded at the end. [CODE]

---

## 4. Conductor coordinator

<p align="center"><img src="../assets/conductor-dag.png" width="820"
  alt="Conductor: a planner emits a subtasks/model/access plan, executed as a recursive DAG with selective context routing"></p>

### 4.1 Overview

```
  problem
     │
     ▼
  conductor.py
  plan_problem()         ← build_conductor_prompt → call_spec → parse_plan
     │ Plan
     ▼
  executor.py
  run_workflow()
     │
     ▼
  ┌──────────────────────────────────┐
  │           run_step               │ ──> END (after last step)
  │  cursor → _build_context         │
  │        → worker_fn / recurse     │
  │        → advance cursor          │
  └──────────┬───────────────────────┘
             │  Command(goto="run_step")  [advance]
             └──────────────────────────────────────┘
```

### 4.2 The planner (`scaffold/conductor.py`, `scaffold/prompts.py`)

`plan_problem(problem, ...)` calls `build_conductor_prompt` to assemble a system
prompt (describing the output format and constraints) + few-shot examples + a
user message, invokes the planner model via `call_spec` (the same measured path as
a worker call), and parses the reply with `parse_plan`.

The planner model is `FUGU_CONDUCTOR_MODEL` (default `openai/gpt-oss-120b` on
OpenRouter).  It is a `WorkerSpec` that is **not** a pool member; it rides the
identical measured `call_spec` path so planner tokens appear in the `CostLedger`.
[CODE]

### 4.3 The plan format (`scaffold/plan.py`)

The Conductor's output is three parallel Python list assignments:

```python
subtasks    = [...]   # list[str]  — one instruction per step
model_id    = [...]   # list[int]  — pool index (0..n_models-1) or n_models for recurse
access_list = [...]   # list[list[int]] — indices of earlier steps this step may read
```

`parse_plan` extracts them with a regex, evaluates each with `ast.literal_eval`
(never `eval`/`exec`), and validates the structure before returning an immutable
`Plan(steps=tuple[Step, ...])`.  A malformed reply returns `None`; the executor
treats `None` as `FAILURE` (empty string). [CODE]

### 4.4 The executor (`scaffold/executor.py`)

The executor is a `StateGraph(WorkflowState)` with a single `run_step` node that
advances a `cursor` through the plan's steps in index order.

**Selective context routing** — `_build_context(plan, problem, outputs, i)` assembles:
- the original problem,
- the outputs of steps whose index is in `plan.steps[i].access`,
- the current step's subtask.

Steps see only what their `access` list permits — not the full transcript. [CODE]

**Recursion** — a step with `model == n_models` delegates its subtask back to the
Conductor via `run_workflow`.  Recursion is bounded both by the explicit `max_depth`
counter (default 2) AND by LangGraph's `recursion_limit` (set to 25 in the
executor). [CODE]

**Final answer** — the output of the last step in the plan.  An empty plan, a plan
exceeding `max_steps` (default 5), or exhausted recursion depth returns `FAILURE`
(`""`). [CODE]

---

## 5. The surfaces

### 5.1 `runtime.run_coordinator`

The single dispatcher that the CLI and serve endpoint call.  It resolves three
modes in order:

1. **Mock** (`mock=True` or `FUGU_MOCK=1`) — wires the deterministic offline seams
   from `mock.py`; zero network calls, zero spend.
2. **Conductor** — calls `run_conductor`; needs only an API key, no torch.
3. **TRINITY** — loads the trained coordinator from a `.npy` checkpoint
   (`FUGU_TRINITY_CKPT` or `FUGU_CKPT`); needs the `[train]` extra (torch +
   transformers).  The `torch` import is guarded with `importlib.util.find_spec` so
   the module is importable on a core-only install. [CODE]

### 5.2 OpenAI-compatible serve endpoint (`serve/app.py`)

`POST /v1/chat/completions` accepts OpenAI-format requests.  The `model` field maps
to a coordinator: `fugu-trinity` → TRINITY, `fugu-conductor` → Conductor, bare
`fugu` or unrecognized → the default.  Token usage in the response reflects real
measured worker spend via `CostLedger` (zero in mock mode).  The server is stdlib
`http.server.ThreadingHTTPServer` — no FastAPI/uvicorn dependency.  Also serves
`GET /v1/models` and `GET /health`. [CODE]

### 5.3 `fugu` CLI (`cli.py`)

```
fugu route "<question>"     # TRINITY (or --coordinator conductor)
fugu conduct "<question>"   # Conductor
fugu serve [--host] [--port]
fugu eval                   # delegates to scripts/run_eval.py
fugu train                  # delegates to scripts/run_trinity_poc.py
fugu --self-test             # offline smoke, both coordinators (zero keys)
fugu --demo                  # offline demo on a toy problem
```

`--mock` on `route`/`conduct` forces offline mode without touching the environment.
`--self-test` and `--demo` are always offline. [CODE]

### 5.4 Offline mock seams (`mock.py`)

`mock_decide_fn`, `mock_trinity_worker_fn`, `mock_conductor_fn`, and
`mock_conductor_worker_fn` are deterministic implementations of the injectable
seams.  Wired through the same LangGraph graphs as the real coordinators — the
graphs' control flow (loop, plan→execute) runs in full; only the network calls are
replaced.  Outputs are clearly labelled `[mock …]`. [CODE]
