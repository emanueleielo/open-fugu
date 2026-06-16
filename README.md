<div align="center">

# 🐡 open-fugu

**An open-source replication of Sakana AI's Fugu — learned multi-agent LLM coordination.**

Rebuilds the two coordinators from the ICLR 2026 papers **TRINITY** and **Conductor**
on top of [🦜🔗 **LangChain**](https://github.com/langchain-ai/langchain) and
[**LangGraph**](https://github.com/langchain-ai/langgraph).

[![Built with LangChain](https://img.shields.io/badge/Built%20with-LangChain-1C3C3C?logo=langchain&logoColor=white)](https://github.com/langchain-ai/langchain)
[![Built with LangGraph](https://img.shields.io/badge/Powered%20by-LangGraph-FF6F61)](https://github.com/langchain-ai/langgraph)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

</div>

---

## What is this?

A small, learned **coordinator** decides — per task — *which* LLM in a diverse pool should
do *what*, then orchestrates them to an answer that beats any single model. open-fugu
reproduces both coordinators from Sakana's research:

- **Conductor** — a 7B coordinator (trained with GRPO) that writes an agentic workflow as
  natural-language sub-tasks + model assignments + a selective context graph.
- **TRINITY** — a 0.6B coordinator + tiny linear head (trained with sep-CMA-ES) that assigns
  roles (Thinker / Worker / Verifier) over a cyclic multi-turn loop.

Both are built as **LangGraph** graphs and route over a pool of open + closed workers.
open-fugu adds a **cost-aware reward** so the coordinator learns to prefer cheaper models
when they're good enough — giving you a tunable accuracy/cost frontier.

## Why LangGraph?

TRINITY is a **cyclic** multi-turn loop and Conductor is **recursive** — both need stateful
graphs with cycles, which is exactly what LangGraph models natively. open-fugu is meant to be
a clean, idiomatic LangGraph reference implementation for *learned* multi-agent coordination.

## Quickstart

```bash
pip install open-fugu
cp .env.example .env   # add your OPENROUTER_API_KEY (and optional direct keys)
```

> Full training/eval docs in [`docs/`](docs/). Pre-trained checkpoints on Hugging Face.

## Status

🚧 Early development — see the roadmap. Core scaffold + cost-aware training in progress.

---

## Disclaimer

open-fugu is an **independent, unaffiliated** open-source replication of the methods described
in the TRINITY and Conductor papers. It is **not** affiliated with, endorsed by, or connected
to Sakana AI. *"Fugu"* is a trademark of Sakana AI; it is used here only to describe what this
project replicates.

## License

[Apache-2.0](LICENSE).
