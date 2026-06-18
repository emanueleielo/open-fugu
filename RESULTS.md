# Phase-8 Results — TRINITY coordinator vs its pool

Faithful held-out evaluation of the trained 0.6B TRINITY coordinator
(`checkpoints/trinity_poc_full.npy`) against **each individual worker in its
pool** and the **per-question-best oracle** upper bound — the core claim of
arXiv 2512.04695 ("the coordinator beats every single model in its pool"),
measured entirely in our own harness (no leaderboard numbers).

Reproduce: `python scripts/run_eval.py` (writes `eval_results.json`), then
`python scripts/plot_eval.py` (chart + table). Held-out is built **disjoint from
training** by excluding the training problem ids (in-distribution sources) and
using never-trained sources (zero-shot OOD).

## Setup

- **Pool (8, all small/cheap open models via OpenRouter):** deepseek-v4-flash,
  qwen3-30b-a3b, mistral-small-3.2-24b, nemotron-3-nano-30b, ling-2.6-flash,
  gemma-3-12b, gemma-3-4b, granite-4.1-8b.
- **In-distribution held-out (160):** 40 each from MATH-500, MMLU, LiveCodeBench, RLPR.
- **Zero-shot OOD held-out (110):** GPQA-Diamond (40), AIME-2025 (30), BigCodeBench (40).
- Coordinator `max_turns=5`; workers 4096 tok @ temp 0.2. Metric: accuracy / pass@1.
- **Cost: $0.58** total API (3506 calls, 63 min on one RTX 4090).

## Result

| Track | Coordinator | Best single worker | Oracle (upper bound) | Verdict |
|---|---|---|---|---|
| **OOD** (110, zero-shot) | **0.540** | 0.498 (qwen) | 0.694 | ✅ **beats every worker** |
| **in-dist** (160) | 0.518 | 0.525 (deepseek) | 0.669 | 🟰 ties best (beats 7/8) |

![summary](results/eval_summary.png)

**Coordinator accuracy by domain:** in-dist code **0.948**, math 0.725, knowledge
0.250, reasoning 0.150; OOD knowledge 0.650, code 0.510, math 0.433.

## Honest reading

- **The method works.** On the harder **zero-shot OOD** track the coordinator
  beats *every* worker (+4.2 pts over the best), generalizing to three benchmarks
  it never trained on — the paper's claim, reproduced.
- **In-distribution it ties** the single best worker (deepseek, 0.518 vs 0.525 — a
  one-problem gap over 160), beating the other 7. With a **cheap, homogeneous**
  pool (all small same-class models) the orchestration margin is thin; the paper's
  pool is frontier models, where routing buys more.
- **Routing headroom remains:** coordinator 0.52–0.54 sits well below the oracle
  0.67–0.69, so a perfect router would do substantially better.
- **Cost/efficiency:** the coordinator uses ~5 calls/problem (it runs the full
  turn budget) vs 1 for a single worker — ~5× the calls for that margin. This POC
  optimizes pure accuracy; a cost-aware reward is a documented future extension.

This is a faithful demonstration of the method on an affordable pool, **not** a
SOTA number — see the deviations noted in `_internal/PLAN.md`.
