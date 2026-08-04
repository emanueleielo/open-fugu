<div align="center">

# 🐡 open-fugu

**Sakana AI's _Fugu_, rebuilt on LangGraph** — two trained coordinators,
**TRINITY** + **Conductor**, that orchestrate a pool of LLMs, run offline,
serve behind one endpoint, and train yourself.

[![CI](https://github.com/emanueleielo/open-fugu/actions/workflows/ci.yml/badge.svg)](https://github.com/emanueleielo/open-fugu/actions/workflows/ci.yml)
[![Built with LangChain](https://img.shields.io/badge/Built%20with-LangChain-1C3C3C?logo=langchain&logoColor=white)](https://github.com/langchain-ai/langchain)
[![Powered by LangGraph](https://img.shields.io/badge/Powered%20by-LangGraph-FF6F61)](https://github.com/langchain-ai/langgraph)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)

</div>

---

A trained **coordinator** looks at each task, decides which model in a pool should
do what, and drives them to a single answer. open-fugu rebuilds both of Sakana's
Fugu coordinators as idiomatic **LangGraph** graphs over a shared worker layer —
and routes *every* model call through LangChain — so the whole system reads as one
clean, hackable reference for *trained* multi-agent orchestration.

```text
   your task ─▶  coordinator (trained)  ─▶  pool of LLM workers  ─▶  one answer
                 ├─ TRINITY   : cyclic thinker→worker→verifier loop
                 └─ Conductor : plan → execute (recursive DAG, routed context)
```

## Try it in 30 seconds — no keys, no GPU

```bash
pip install -e ".[dev]"
fugu --demo         # runs BOTH coordinators offline on a toy problem
fugu --self-test    # CI-style smoke of both graphs; exits 0 / 1
```

`--demo` and `--self-test` drive the **real** LangGraph graphs with deterministic
mock workers — zero spend, zero keys. To go live, drop in one key:

```bash
cp .env.example .env                       # one OPENROUTER_API_KEY reaches every worker
fugu conduct "Plan, then solve: <your problem>"
```

## Two coordinators, one worker layer

Both graphs return a plain `str`, accept a `CostLedger`, and expose injectable seams
so you can drive the entire graph in a unit test with no network.

<details open>
<summary><b>TRINITY</b> — a cyclic, three-role loop (the low-latency head)</summary>

A frozen **0.6B Qwen3** + a tiny linear head (trained with **sep-CMA-ES**) reads the
penultimate-token hidden state and, each turn, picks **which model** plays **which
role**:

- **worker** drafts a candidate answer;
- **thinker** never answers — it emits a one-shot `suggestion` + role hint that steers
  the next turn;
- **verifier** replies `ACCEPT` (stop) or `REJECT` (keep going).

Implemented as a single self-looping LangGraph node — the natural shape for a cyclic,
multi-turn policy.
</details>

<p align="center"><img src="assets/trinity-loop.png" width="840"
  alt="TRINITY: a frozen 0.6B head reads its penultimate hidden state and routes (model, role) each turn over a cyclic thinker/worker/verifier loop that stops on a verifier ACCEPT"></p>

<details open>
<summary><b>Conductor</b> — a recursive plan→execute DAG (the high-quality head)</summary>

A planner emits an agentic workflow as three aligned lists — *subtasks*, *one model
per step*, and *which earlier outputs each step may read*. The executor runs the steps
with **selective context routing** (a step sees only what it's routed, never the whole
transcript), and any step can **recurse** back into the planner, bounded by depth.
</details>

<p align="center"><img src="assets/conductor-dag.png" width="840"
  alt="Conductor: a planner emits a subtasks/model/access plan, executed as a recursive DAG with selective context routing"></p>

> Full walkthrough of both graphs and the all-LangChain invariant: **[docs/DESIGN.md](docs/DESIGN.md)**.

## Three ways to drive it

```bash
# 1) CLI
fugu route   "<q>"     # via TRINITY
fugu conduct "<q>"     # via Conductor
```

`conduct` (and the `fugu-conductor` model below) needs only `OPENROUTER_API_KEY`.
`route` (and the bare `fugu` / `fugu-trinity` models, the server's default) runs the
*trained* TRINITY head, so it also needs the `[train]` extra and a checkpoint from
`fugu train` in `FUGU_TRINITY_CKPT`; set `FUGU_COORDINATOR=conductor` to make the
Conductor the default instead. Add `--mock` to either command to run offline.

```python
# 2) Library
from open_fugu.scaffold.conductor import run_conductor
print(run_conductor("Derive the quadratic formula, then state it in one line."))
```

```bash
# 3) OpenAI-compatible server (stdlib only — no FastAPI/uvicorn)
fugu serve   # POST /v1/chat/completions · GET /v1/models · /health
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"fugu-conductor","messages":[{"role":"user","content":"hi"}]}'
```

Point any OpenAI client at the server: the pool stays hidden, you get one answer back.
It binds to `127.0.0.1` by default; before exposing it (`--host 0.0.0.0`), set
`FUGU_SERVE_API_KEY` so every `/v1/*` call must send `Authorization: Bearer <key>`
(the `api_key` of an OpenAI client), since each request spends your provider credits.

## Train your own

The faithful **sep-CMA-ES** loop ships as a first-class feature — train a coordinator
against *your* pool, no Sakana weights required:

```bash
pip install -e ".[train]"     # adds torch + transformers + cma
python -m open_fugu.data.build --out data/poc_batch.jsonl --limit 16   # training batch (downloads from HF)
fugu train                    # sep-CMA-ES; writes checkpoints/trinity_poc.npy every generation
fugu eval                     # held-out: coordinator vs each worker vs a per-question oracle
```

Both run from a source checkout and spend real API budget (`OPENROUTER_API_KEY`).
`fugu train` reads its batch from `FUGU_BATCH` (default `data/poc_batch.jsonl`);
`fugu eval` reads the checkpoint from `FUGU_CKPT` and excludes the training ids in
`FUGU_TRAIN_BATCH` (default `data/full_batch.jsonl`). Every knob is documented in the
docstrings of `scripts/run_trinity_poc.py` and `scripts/run_eval.py`.

## Background — the method we reimplement

Sakana reports that *Fugu* and *Fugu-Ultra* match or beat frontier models across a broad
benchmark suite. Those are **Sakana's published numbers for their trained system on
frontier pools** — shown here as context for *why the method is worth reimplementing*,
not as open-fugu's results:

<p align="center"><img src="assets/benchmark-sakana.png" width="900"
  alt="Sakana's reported Fugu / Fugu-Ultra benchmark scores vs frontier models — Sakana's published numbers, NOT open-fugu's"></p>

<sub>Recreated chart (our design); data from Sakana AI — arXiv:2512.04695 · sakana.ai/fugu.
open-fugu reproduces the <b>method</b>, not these numbers (see below).</sub>

## Faithful — and honest about the limits

open-fugu reproduces the *mechanism*: identity at init (δ=0), the three roles that
genuinely emerge, an `ACCEPT`-terminated loop, and a training loop that runs to
convergence — all on an affordable **open** pool. That's a demonstration of the method,
**not** a leaderboard number (the papers route frontier pools — a different regime, and
we make no cross-regime claim).

| Read this | For |
|---|---|
| **[RESULTS.md](RESULTS.md)** | what we show — incl. the `w_turn` shaping-term insight |
| **[docs/DEVIATIONS.md](docs/DEVIATIONS.md)** | every delta from the papers, with provenance tags |
| **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)** | *when* a trained router actually pays off |

## Citing

Please cite this repository ([CITATION.cff](CITATION.cff)) and the papers it
reimplements — TRINITY (`arXiv:2512.04695`) and Conductor (`arXiv:2512.04388`).

---

**Disclaimer.** An independent, unaffiliated reimplementation of the methods described
in the TRINITY and Conductor papers. Not affiliated with, endorsed by, or connected to
Sakana AI. _"Fugu"_ is a trademark of Sakana AI, used here only to name what this project
reimplements.

**License.** [Apache-2.0](LICENSE).
