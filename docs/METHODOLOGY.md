# Methodology: choosing a pool where a trained router can pay

A trained LLM coordinator can only help if its **pool** leaves something for a
router to capture. This note documents how open-fugu selects that pool — a small,
reproducible probe (`tools/probe_pool_v2.py`) and the principle behind it. It is a
*method* note: it describes properties of routing over a pool, not a benchmark
score. (For what the implementation demonstrates, see [RESULTS.md](../RESULTS.md);
for deltas vs. the papers, see [DEVIATIONS.md](DEVIATIONS.md).)

## When does routing pay?

Routing a task to the best member of a pool beats always using one model only to
the extent the pool is **complementary**. Two conditions have to hold together —
and the probe measures both:

1. **Headroom.** The per-question *oracle* (correct if *any* worker is correct)
   must sit well above the best single worker. If one model is already near the
   oracle, there is little a router can add. `[CODE]`
2. **Learnability.** The per-question best model must be **predictable from a
   feature the coordinator can actually read** — chiefly the task *domain*. Oracle
   headroom that is essentially per-question noise is not routable by any trainable
   policy. `[CODE]`

A pool can have large headroom yet be unroutable (condition 1 without 2), or be
perfectly learnable yet pointless (condition 2 without 1). Both matter.

## The selection objective: out-of-sample domain-router margin

An early version of the probe selected pools by the per-question oracle alone —
maximizing an **unreachable** ceiling. That produced a *dominated* pool: a single
generalist accounted for most of the oracle, so no trainable router could beat the
best single worker. The lesson is general and worth stating plainly:

> **Maximizing oracle headroom is the wrong objective.** It rewards pools that one
> model already dominates. What you want is *realizable* margin.

So the probe (`tools/probe_pool_v2.py`) selects by a conservative, honest proxy for
what a trained router can actually realize — the **2-fold, out-of-sample
domain-router margin**:

```
for each fold (split every domain's problems in half):
    on the SELECT half, pick each domain's best worker
    on the held-out TEST half, route each problem to its domain's pick
    margin = domain_router_accuracy(test) − best_single_accuracy(test)
score = average margin over both folds        # oracle reported only as context
```

Why this proxy:

- **Domain-level**, so it is robust to per-question noise.
- **Domain routing is the *easiest* policy to learn**, so the margin is
  *conservative*: if even a fixed domain→model table beats the best single worker
  out-of-sample, a trained 0.6B coordinator plausibly can too. `[INFER]`
- **Out-of-sample** (select on one half, measure on the other), so there is no
  peeking.

The probe uses the **same worker harness as training/eval** (`call_worker` with the
solver system prompt, `max_tokens=4096`, `temperature=0.2`, `verify()` full-credit),
and also records per-model **latency** (p50/p90) and **reliability** (empty/error
rate) so slow or flaky providers are dropped from *data*, not guesswork. The pool is
then grown greedily by marginal contribution until the gain saturates — for the
shipped pool, at four workers. Selection writes `results/pool_probe_v2.json` and does
**not** mutate `pool.py`; the chosen pool (with per-model notes) lives in
`src/open_fugu/pool.py`. `[CODE]`

## Why cheap, homogeneous pools have a thin margin

This is a property of the *method*, stated neutrally: small, same-class open models
tend to be **generalists** — strong on the same tasks, weak on the same tasks. Their
oracle is high but **dominated** by one member, and the domain-router margin is
correspondingly thin: there is simply little complementary, learnable structure for
a router to exploit. The regime where a trained router pays off is a **diverse** pool
whose members are genuinely best at *different* things (the frontier pools of the
papers are one such regime). open-fugu runs on an affordable open pool to demonstrate
the *mechanism* end-to-end; that is a different regime from the papers, and we make
no cross-regime comparison.

## The verifier gap (a second ceiling)

TRINITY terminates when its **verifier** accepts an answer. The coordinator's
achievable accuracy is therefore bounded not only by what some worker *can* produce
(the oracle) but by whether the verifier can *recognize* a correct answer when it
sees one. A weak verifier caps useful accuracy below the oracle regardless of
routing quality. This is why role quality — not just model choice — matters, and it
is a natural place for future work (stronger verifier prompting / a trained
verifier). `[INFER]`

## Reproduce

```bash
PYTHONPATH=src python tools/probe_pool_v2.py --math 60 --code 60 --know 60
# -> results/pool_probe_v2.json  (selection only; does not modify pool.py)
```

Requires worker API access (it calls the candidate models). The probe is a research
tool, not part of the shipped package surface.
