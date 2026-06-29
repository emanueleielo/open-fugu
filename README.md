<div align="center">

<img src="assets/social-preview.png" alt="open-fugu" width="760">

# 🐡 open-fugu

**A LangGraph-native open reimplementation of Sakana AI's Fugu — learned LLM orchestration (TRINITY + Conductor).**

[![CI](https://github.com/emanueleielo/open-fugu/actions/workflows/ci.yml/badge.svg)](https://github.com/emanueleielo/open-fugu/actions/workflows/ci.yml)
[![Built with LangChain](https://img.shields.io/badge/Built%20with-LangChain-1C3C3C?logo=langchain&logoColor=white)](https://github.com/langchain-ai/langchain)
[![Powered by LangGraph](https://img.shields.io/badge/Powered%20by-LangGraph-FF6F61)](https://github.com/langchain-ai/langgraph)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Stars](https://img.shields.io/github/stars/emanueleielo/open-fugu?style=social)](https://github.com/emanueleielo/open-fugu)

</div>

---

## The mechanism in one breath

A small, learned **coordinator** decides — per task — *which* model in a diverse pool
does *what*, then orchestrates them to a single answer. open-fugu reimplements **both**
coordinators from Sakana AI's Fugu research as idiomatic **LangGraph** graphs:

- **TRINITY** — a 0.6B coordinator + a tiny linear head (trained with **sep-CMA-ES**) that,
  each turn, routes `(model, role)` over a **cyclic** thinker → worker → verifier loop; the
  loop stops when a verifier says `ACCEPT`.
- **Conductor** — a coordinator that emits an **agentic-workflow plan** (subtasks + model
  assignments + a selective access graph), executed as a **recursive** DAG where each step
  sees only the outputs it's routed.

Both run over the same worker pool, return a `str`, and take a `CostLedger`. **Every LLM call
goes through LangChain** (`ChatOpenAI` / `init_chat_model` + `.invoke()`) — no raw provider
SDKs. The two graphs are a clean reference for *learned* multi-agent coordination on LangGraph.

## Quickstart

```bash
git clone https://github.com/emanueleielo/open-fugu && cd open-fugu
pip install -e ".[dev]"            # core + pytest/ruff (Conductor, serve, CLI — no GPU)

# Zero keys, zero spend — runs the REAL graphs with deterministic mock workers:
fugu --self-test                   # offline smoke of both coordinators (exit 0/1)
fugu --demo                        # offline demo: TRINITY routing trace + Conductor plan
```

Then add keys and route a real problem:

```bash
cp .env.example .env               # add OPENROUTER_API_KEY (one key reaches every worker)

fugu conduct "Plan and solve: a train goes 240 km at 80 km/h — how long does it take?"
fugu route   "<your problem>"      # TRINITY  (needs the [train] extra + a checkpoint)
```

Serve it behind an **OpenAI-compatible** endpoint (stdlib only, no extra deps):

```bash
fugu serve                         # POST /v1/chat/completions · GET /v1/models · /health
# offline: FUGU_MOCK=1 fugu serve  (no keys)
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"fugu-conductor","messages":[{"role":"user","content":"hello"}]}'
```

TRINITY training/eval need the heavier extra: `pip install -e ".[train]"` (torch + transformers).
Benchmarks are pulled from Hugging Face at runtime by the loaders (nothing is redistributed).

## What's here

| Stage | What | Status | Proof |
|---|---|---|---|
| **Replicate** | both coordinators as LangGraph graphs (cyclic TRINITY + recursive Conductor) | ✅ | [`scaffold/`](src/open_fugu/scaffold) · [DESIGN](docs/DESIGN.md) |
| **Train** | faithful sep-CMA-ES loop for the 0.6B TRINITY head (runs to checkpoints) | ✅ | [`training/`](src/open_fugu/training) · [RESULTS](RESULTS.md) |
| **Evaluate** | reproducible held-out harness: coordinator vs pool vs per-question oracle, with routing trace | ✅ | [`scripts/run_eval.py`](scripts/run_eval.py) · `fugu eval` |
| **Serve** | OpenAI-compatible endpoint + unified `fugu` CLI + offline mock mode | ✅ | [`serve/`](src/open_fugu/serve) · [`cli.py`](src/open_fugu/cli.py) |
| **Test** | network-free pytest suite (offline via `FUGU_MOCK=1`) | ✅ | [`tests/`](tests) · [CI](.github/workflows/ci.yml) |

## Results — honestly

open-fugu demonstrates the **method and mechanism** faithfully: the architecture initializes
correctly (identity at δ=0), the cyclic loop enforces the three roles and terminates on
`ACCEPT`, the sep-CMA-ES loop runs to checkpoints, and the eval harness is reproducible. It is
**not** a SOTA/leaderboard result — the papers use frontier pools; an affordable open pool is a
different regime, and we make no cross-regime comparison.

→ See **[RESULTS.md](RESULTS.md)** for what we show (and what we don't), including the `w_turn`
shaping-term insight, and **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)** for *when* learned
routing pays.

## Why LangGraph?

TRINITY is a **cyclic** multi-turn loop; Conductor is **recursive**. Both are stateful graphs
with cycles — exactly what LangGraph models natively. The implementation leans into that:
TRINITY is a single self-looping node (`Command(goto=...)`), Conductor a cursor-advancing graph
with bounded recursion. See **[docs/DESIGN.md](docs/DESIGN.md)** and the documented
**[deviations](docs/DEVIATIONS.md)** from the papers.

## Related work

This is an **independent** reimplementation and not the only Fugu replication.
[the reverse-engineered reference](the reverse-engineered reference) is a valuable, checkpoint-verified
reverse-engineering and is strong on serving/CLI surface and fidelity proofs — we build on its
public findings gratefully (e.g. the `w_turn` value and its flagged-uncertain sign). It is built
on raw `litellm`; open-fugu takes a different implementation path, summarized below.

Where open-fugu differs, stated factually:

- **LangChain/LangGraph-native throughout** — both coordinators are idiomatic LangGraph graphs
  and every LLM call flows through LangChain.
- **The faithful sep-CMA-ES TRINITY loop is implemented and run** to our own checkpoints, with a
  reproducible held-out eval harness shipped as a tool.
- **The `w_turn` sign is exposed and exercised** as a knob (`FUGU_W_TURN`) — an empirical data
  point on our replica (not a claim about Sakana's ground truth).
- **A network-free pytest suite** and explicit, tagged **provenance** on non-obvious constants.

## Citation

If you use open-fugu, please cite this repo ([CITATION.cff](CITATION.cff)) **and** the original
Sakana AI papers it reimplements:

- TRINITY — arXiv:2512.04695
- Conductor — arXiv:2512.04388

## Disclaimer

open-fugu is an **independent, unaffiliated** open-source reimplementation of the methods
described in the TRINITY and Conductor papers. It is **not** affiliated with, endorsed by, or
connected to Sakana AI. *"Fugu"* is a trademark of Sakana AI, used here only to describe what
this project reimplements.

## License

[Apache-2.0](LICENSE).
