"""Phase 1 pool probe — select the worker pool by EMPIRICAL COMPLEMENTARITY.

Read `_internal/REBUILD_PLAN.md` §"PHASE 1" first. The principle (decided
2026-06-28, backed by our own data): the best pool for us MAXIMIZES per-problem
accuracy COMPLEMENTARITY (the marginal oracle), NOT individual benchmark
strength. A model earns a slot iff it is the UNIQUE solver on some problems
(raises the oracle = "correct if ANY selected worker is correct").

What this script does (selection only — it does NOT modify `pool.py`):
  1. Probe ~15 lineage-diverse candidates on a small 3-way held-out set
     (math / code / knowledge, built with the Phase-0-fixed harness so MCQ
     options are rendered via `Problem.as_prompt()`).
  2. Score every (candidate, problem) with the real `call_worker` + `verify`
     path, concurrently, under a hard $ cap (env FUGU_PROBE_CAP).
  3. Build a binary score matrix, report per-candidate accuracy + reliability +
     cost, then GREEDILY select the 5-6 that maximize the oracle, with a
     reliability gate that drops anything erroring/empty under load.
  4. Print a readable report and write `results/pool_probe.json` (reproducible).

The worker call path mirrors `scripts/run_eval.py` exactly:
    call_worker(cid, problem.as_prompt(), system=SOLVE_SYS, ledger=...).text
then `verify(problem, text)`. (Note: `call_worker` uses its own flat
`max_tokens=4096` default — it does NOT apply `max_tokens_for(domain)`; run_eval
doesn't override it either, so neither do we. Cost is bounded by FUGU_PROBE_CAP.)

NOTE: candidate specs are registered into `POOL_BY_ID` at runtime so
`call_worker` (which looks ids up there) can reach them with full keyring
failover + cost tracking. `src/open_fugu/pool.py` itself is left untouched — the
user applies the chosen pool later, after a separate eval on the OLD pool.

  PYTHONPATH=src .venv/bin/python scripts/probe_pool.py --math 18 --code 18 --know 18
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path

from open_fugu.data.loaders import load as load_source
from open_fugu.data.schema import Problem
from open_fugu.eval.verify import verify
from open_fugu.pool import Tier, WorkerSpec
from open_fugu.workers.concurrency import CircuitBreaker, CircuitBreakerOpen, parallel_map
from open_fugu.workers.cost import CostLedger, call_worker

# Same solve system prompt the eval uses, so probe scores match eval conditions.
SOLVE_SYS = (
    "You are solving a single problem. Work through it and then state the final "
    "answer clearly (for multiple choice, give the letter; for math, box the result; "
    "for code, return a complete code block)."
)

# ---------------------------------------------------------------------------
# Candidate models — all verified on OpenRouter 2026-06-28 per REBUILD_PLAN §1.1.
# Trust these ids (do NOT web-check). Lineage spread (~10 families): Qwen, OpenAI,
# DeepSeek, Meta, GLM, Mistral, NVIDIA, Microsoft, Google, IBM — different
# training => different errors => complementarity. The small/cheap trio are
# CONTROLS to confirm they're dead weight (drop if they add ~0 oracle).
# tier=Tier.OPEN, direct_provider/direct_model=None (all served via OpenRouter).
# prices are $/1M (in, out).
# ---------------------------------------------------------------------------
def _c(cid: str, model: str, p_in: float, p_out: float, note: str) -> WorkerSpec:
    return WorkerSpec(
        id=cid, tier=Tier.OPEN, direct_provider=None, direct_model=None,
        openrouter_model=model, price_in=p_in, price_out=p_out, note=note,
    )


CANDIDATES: list[WorkerSpec] = [
    _c("qwen-235b",    "qwen/qwen3-235b-a22b-2507",                  0.09, 0.10, "general anchor (Qwen 235B MoE, non-thinking 2507)"),
    _c("gpt-oss-120b", "openai/gpt-oss-120b",                        0.03, 0.15, "general (OpenAI-oss 120B)"),
    _c("deepseek-v32", "deepseek/deepseek-v3.2",                     0.23, 0.34, "general (DeepSeek V3.2)"),
    _c("llama-70b",    "meta-llama/llama-3.3-70b-instruct",          0.10, 0.32, "general (Meta Llama 3.3 70B)"),
    _c("glm-air",      "z-ai/glm-4.5-air",                           0.13, 0.85, "general/code (GLM 4.5 Air)"),
    _c("qwen-coder",   "qwen/qwen3-coder-30b-a3b-instruct",          0.07, 0.27, "CODE specialist (Qwen3 Coder 30B-A3B)"),
    _c("codestral",    "mistralai/codestral-2508",                   0.30, 0.90, "CODE alt (Mistral Codestral 2508)"),
    _c("qwen-know",    "qwen/qwen3.6-27b",                           0.26, 2.39, "KNOWLEDGE specialist (Qwen3.6 27B)"),
    _c("nemotron-49b", "nvidia/llama-3.3-nemotron-super-49b-v1.5",   0.40, 0.40, "MATH/sci (NVIDIA Nemotron Super 49B v1.5)"),
    _c("phi-4",        "microsoft/phi-4",                            0.07, 0.14, "MATH/reason-for-size (Microsoft Phi-4)"),
    _c("gemma-27b",    "google/gemma-3-27b-it",                      0.08, 0.16, "mid (Google Gemma 3 27B)"),
    _c("mistral-24b",  "mistralai/mistral-small-24b-instruct-2501",  0.05, 0.08, "mid cheap (Mistral Small 24B 2501)"),
    _c("gpt-oss-20b",  "openai/gpt-oss-20b",                         0.03, 0.14, "small (OpenAI-oss 20B) — CONTROL"),
    _c("llama-8b",     "meta-llama/llama-3.1-8b-instruct",           0.02, 0.03, "small cheap (Meta Llama 3.1 8B) — CONTROL"),
    _c("granite-8b",   "ibm-granite/granite-4.1-8b",                 0.05, 0.10, "small (IBM Granite 4.1 8B) — CONTROL"),
]
CANDIDATES_BY_ID = {c.id: c for c in CANDIDATES}

# 3-way probe mix (RLPR dropped, per Phase 0). Two sources per domain; the first
# source listed receives the rounding remainder when a domain count is odd.
DOMAIN_SOURCES: dict[str, list[str]] = {
    "math": ["math500", "aime"],
    "code": ["livecodebench", "bigcodebench"],
    "knowledge": ["mmlu", "gpqa_diamond"],
}

# A "hit" (entry in the {0,1} score matrix) means FULL credit: math/mcq are
# already binary; code requires ALL hidden tests to pass. Full-solve is the clean
# complementarity signal (a model that passes 80% of tests is not a "solver").
_FULL_CREDIT = 1.0 - 1e-9


# ---------------------------------------------------------------------------
# Probe-set construction
# ---------------------------------------------------------------------------
def _split_counts(total: int, k: int) -> list[int]:
    """Distribute `total` across `k` sources; earlier sources get the remainder."""
    base, rem = divmod(total, k)
    return [base + (1 if i < rem else 0) for i in range(k)]


def build_probe(counts_by_domain: dict[str, int], pad: int = 24) -> tuple[list[Problem], dict[tuple[str, str], int]]:
    """Build the probe set; return (problems sorted by id, composition counts).

    Per domain, the count is split across its two sources. GPQA is gated (HF) —
    its load is wrapped in try/except; on failure its quota is redistributed to
    the sibling source (mmlu) so the knowledge domain still fills. Deterministic:
    each source is taken in native (file) order and the final list is sorted by id.
    """
    problems: list[Problem] = []
    composition: dict[tuple[str, str], int] = {}

    for domain in ("math", "code", "knowledge"):
        total = counts_by_domain.get(domain, 0)
        if total <= 0:
            continue
        sources = DOMAIN_SOURCES[domain]
        want = dict(zip(sources, _split_counts(total, len(sources))))

        # Load each source with want>0 (limit padded to cover any redistribution).
        pools: dict[str, list[Problem] | None] = {}
        for src in sources:
            if want[src] <= 0:
                continue
            try:
                pools[src] = load_source(src, limit=total + pad)
                print(f"  [probe] loaded {src:<14} {len(pools[src])} problems "
                      f"(want {want[src]})", flush=True)
            except Exception as exc:  # gated/unavailable (e.g. GPQA without HF terms)
                pools[src] = None
                print(f"  [probe] source {src!r} FAILED to load "
                      f"({type(exc).__name__}: {str(exc)[:120]}) — redistributing its "
                      f"quota of {want[src]}", flush=True)

        # Redistribute the quota of any failed source to the surviving siblings.
        alive = [s for s in sources if pools.get(s)]
        deficit = sum(want[s] for s in sources if pools.get(s) is None and want[s] > 0)
        i = 0
        while deficit > 0 and alive:
            want[alive[i % len(alive)]] += 1
            deficit -= 1
            i += 1
        if deficit > 0:
            print(f"  [probe] WARNING: {domain} short by {deficit} (no surviving source)", flush=True)

        for src in sources:
            pool = pools.get(src)
            if not pool:
                continue
            picked = pool[: want[src]]
            problems.extend(picked)
            composition[(domain, src)] = len(picked)

    # Deduplicate by id and sort for reproducibility.
    seen: set[str] = set()
    uniq: list[Problem] = []
    for p in sorted(problems, key=lambda pr: pr.id):
        if p.id not in seen:
            seen.add(p.id)
            uniq.append(p)
    return uniq, composition


# ---------------------------------------------------------------------------
# Oracle / greedy marginal-oracle selection
# ---------------------------------------------------------------------------
def oracle(cids: list[str], pids: list[str], hits: dict[str, dict[str, float]]) -> float:
    """Mean over problems of the MAX hit among `cids` (correct if ANY solves)."""
    if not pids:
        return 0.0
    tot = 0.0
    for pid in pids:
        tot += max((hits[c].get(pid, 0.0) for c in cids), default=0.0)
    return tot / len(pids)


def greedy_select(
    cands: list[str],
    pids: list[str],
    hits: dict[str, dict[str, float]],
    indiv_acc: dict[str, float],
) -> tuple[list[str], list[dict]]:
    """Greedy marginal-oracle order over `cands`.

    Start from {}, repeatedly add the candidate that most increases the oracle.
    Deterministic tie-break: higher resulting oracle, then higher individual
    accuracy, then lexicographically smaller id. Returns (order, curve) where
    each curve entry has step / added / oracle / gain.
    """
    remaining = set(cands)
    chosen: list[str] = []
    curve: list[dict] = []
    prev = 0.0
    while remaining:
        scored = [
            (oracle(chosen + [c], pids, hits), indiv_acc.get(c, 0.0), c)
            for c in remaining
        ]
        scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
        orc, _, best = scored[0]
        chosen.append(best)
        remaining.discard(best)
        curve.append({"step": len(chosen), "added": best, "oracle": round(orc, 6),
                      "gain": round(orc - prev, 6)})
        prev = orc
    return chosen, curve


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 1 empirical pool probe (complementarity selection).")
    ap.add_argument("--math", type=int, default=18, help="probe problems from the math domain (split math500+aime)")
    ap.add_argument("--code", type=int, default=18, help="probe problems from the code domain (split livecodebench+bigcodebench)")
    ap.add_argument("--know", type=int, default=18, help="probe problems from the knowledge domain (split mmlu+gpqa)")
    ap.add_argument("--candidates", type=str, default="", help="comma-separated subset of candidate ids (default: all)")
    ap.add_argument("--max-workers", type=int, default=12, help="concurrency for the (candidate,problem) fan-out")
    ap.add_argument("--oracle-eps", type=float, default=0.01, help="recommend smallest prefix within this of the full oracle")
    ap.add_argument("--fail-rate-gate", type=float, default=0.20, help="drop a candidate if (errors+empties)/attempts exceeds this")
    ap.add_argument("--out", type=str, default="results/pool_probe.json", help="output JSON path")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    # Register candidate specs into POOL_BY_ID at runtime so call_worker can reach
    # them with full failover + cost tracking. pool.py on disk is NOT modified.
    from open_fugu.pool import POOL_BY_ID

    if args.candidates.strip():
        wanted = [c.strip() for c in args.candidates.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in CANDIDATES_BY_ID]
        if unknown:
            raise SystemExit(f"unknown candidate id(s) {unknown}; known: {sorted(CANDIDATES_BY_ID)}")
        selected = [CANDIDATES_BY_ID[c] for c in wanted]
    else:
        selected = list(CANDIDATES)
    POOL_BY_ID.update({c.id: c for c in selected})
    cand_ids = [c.id for c in selected]

    cap = float(os.getenv("FUGU_PROBE_CAP", "5.0"))
    print(f"\n=== PHASE 1 POOL PROBE ===", flush=True)
    print(f"candidates: {cand_ids}", flush=True)
    print(f"per-domain counts: math={args.math} code={args.code} know={args.know} "
          f"| max_workers={args.max_workers} | FUGU_PROBE_CAP=${cap:.2f}", flush=True)

    # ---- probe set ----
    print("\nbuilding probe set...", flush=True)
    probe, composition = build_probe({"math": args.math, "code": args.code, "knowledge": args.know})
    if not probe:
        raise SystemExit("probe set is empty — check loaders / HF auth.")
    print("\nrealized probe composition (domain / source -> count):", flush=True)
    by_domain: dict[str, int] = defaultdict(int)
    for (domain, src), n in sorted(composition.items()):
        print(f"  {domain:<10} {src:<16} {n}", flush=True)
        by_domain[domain] += n
    print("  " + "  ".join(f"{d}={n}" for d, n in sorted(by_domain.items()))
          + f"  TOTAL={len(probe)}", flush=True)
    probe_ids = [p.id for p in probe]  # already sorted

    # ---- score every (candidate, problem) ----
    ledger = CostLedger()                          # global, for the spend cap
    breaker = CircuitBreaker(failure_threshold=10_000)  # high: a model failure must NOT abort the probe
    results: list[dict] = []
    res_lock = threading.Lock()

    def _record(d: dict) -> dict:
        with res_lock:
            results.append(d)
        return d

    def run_one(item: tuple[str, Problem]) -> dict:
        cid, problem = item
        rec = call_worker(cid, problem.as_prompt(), system=SOLVE_SYS, ledger=ledger)
        text = rec.text or ""
        empty = not text.strip()
        raw = float(verify(problem, text))
        hit = 1.0 if raw >= _FULL_CREDIT else 0.0
        return _record({
            "cid": cid, "pid": problem.id, "domain": problem.domain, "source": problem.source,
            "raw": raw, "hit": hit, "empty": empty, "error": False, "cost": rec.cost_usd,
        })

    def on_error(item: tuple[str, Problem]) -> dict:
        cid, problem = item
        # Reliability failure: score 0, mark error (the reliability gate counts it).
        return _record({
            "cid": cid, "pid": problem.id, "domain": problem.domain, "source": problem.source,
            "raw": 0.0, "hit": 0.0, "empty": False, "error": True, "cost": 0.0,
        })

    tasks = [(cid, p) for cid in cand_ids for p in probe]
    print(f"\nscoring {len(cand_ids)} candidates x {len(probe)} problems = {len(tasks)} calls ...", flush=True)

    stop = threading.Event()
    t0 = time.time()

    def watch() -> None:
        while not stop.wait(10.0):
            c = ledger.total_usd()
            print(f"[probe +{(time.time()-t0)/60:.1f}m] {len(ledger.records)} calls done "
                  f"| cost ${c:.4f} / cap ${cap:.2f}", flush=True)
            if cap > 0 and c > cap:
                print(f"!!! CAP ${cap:.2f} exceeded (${c:.4f}) -> tripping breaker to abort", flush=True)
                breaker._open = True
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    aborted = False
    try:
        parallel_map(run_one, tasks, max_workers=args.max_workers, breaker=breaker, on_error=on_error)
    except CircuitBreakerOpen as exc:
        aborted = True
        print(f"\n[probe] ABORTED EARLY: {exc}\n  (reporting on the {len(results)} results collected so far)", flush=True)
    finally:
        stop.set()

    elapsed = (time.time() - t0) / 60.0

    # ---- aggregate per candidate ----
    by_model_cost = {m: agg["cost_usd"] for m, agg in ledger.by_model().items()}
    hits: dict[str, dict[str, float]] = {cid: {} for cid in cand_ids}
    per_cand: dict[str, dict] = {}
    for cid in cand_ids:
        rows = [r for r in results if r["cid"] == cid]
        for r in rows:
            hits[cid][r["pid"]] = r["hit"]
        attempts = len(rows)
        n_hit = sum(r["hit"] for r in rows)
        failures = sum(1 for r in rows if r["error"])
        empties = sum(1 for r in rows if r["empty"])
        ok_calls = attempts - failures
        bad = failures + empties
        fail_rate = (bad / attempts) if attempts else 1.0
        accuracy = (n_hit / attempts) if attempts else 0.0
        reliable = attempts > 0 and fail_rate <= args.fail_rate_gate
        per_cand[cid] = {
            "model": CANDIDATES_BY_ID[cid].openrouter_model,
            "accuracy": round(accuracy, 6),
            "n_hit": int(n_hit),
            "attempts": attempts,
            "ok_calls": ok_calls,
            "failures": failures,
            "empty": empties,
            "fail_rate": round(fail_rate, 6),
            "reliable": reliable,
            "cost_usd": round(by_model_cost.get(cid, 0.0), 6),
            "note": CANDIDATES_BY_ID[cid].note,
        }

    indiv_acc = {cid: per_cand[cid]["accuracy"] for cid in cand_ids}
    ran_ids = [cid for cid in cand_ids if per_cand[cid]["attempts"] > 0]

    # ---- greedy over ALL that ran (full curve) ----
    greedy_all_order, greedy_all_curve = greedy_select(ran_ids, probe_ids, hits, indiv_acc)
    full_oracle = oracle(ran_ids, probe_ids, hits)

    # ---- reliability gate + greedy over reliable for the recommendation ----
    reliable_ids = [cid for cid in ran_ids if per_cand[cid]["reliable"]]
    dropped_for_reliability = [cid for cid in ran_ids if not per_cand[cid]["reliable"]]
    rel_order, rel_curve = greedy_select(reliable_ids, probe_ids, hits, indiv_acc)

    # smallest prefix of reliable greedy order within eps of the FULL-set oracle
    target = full_oracle - args.oracle_eps
    saturation_k = None
    for entry in rel_curve:
        if entry["oracle"] >= target:
            saturation_k = entry["step"]
            break
    if saturation_k is None:
        saturation_k = min(6, len(rel_order))
    # Recommend the smallest prefix that reaches the oracle, but target 5-6 and
    # cap at 6: pad up to 5 (diversity/robustness) if it saturates earlier.
    lo = min(5, len(rel_order))
    rec_k = max(min(saturation_k, 6), lo)
    rec_k = min(rec_k, 6, len(rel_order))
    recommended = rel_order[:rec_k]
    rec_oracle = oracle(recommended, probe_ids, hits) if recommended else 0.0

    # ---- report ----
    _print_report(per_cand, cand_ids, greedy_all_curve, full_oracle, rel_curve,
                  recommended, rec_oracle, saturation_k, dropped_for_reliability,
                  args, ledger, elapsed, aborted)

    # ---- JSON ----
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "aborted_on_cap": aborted,
            "cap_usd": cap,
            "max_workers": args.max_workers,
            "oracle_eps": args.oracle_eps,
            "fail_rate_gate": args.fail_rate_gate,
            "counts": {"math": args.math, "code": args.code, "knowledge": args.know},
            "elapsed_min": round(elapsed, 3),
            "total_cost_usd": round(ledger.total_usd(), 6),
            "total_calls": len(ledger.records),
            "system_prompt": SOLVE_SYS,
        },
        "probe_set": {
            "composition": {f"{d}/{s}": n for (d, s), n in sorted(composition.items())},
            "n_problems": len(probe),
            "problem_ids": probe_ids,
            "problems": [{"id": p.id, "domain": p.domain, "source": p.source} for p in probe],
        },
        "candidates": per_cand,
        # score matrix as candidate -> {problem_id: 0/1}
        "score_matrix": {cid: {pid: hits[cid].get(pid, None) for pid in probe_ids} for cid in cand_ids},
        "greedy": {
            "all_order": greedy_all_order,
            "all_curve": greedy_all_curve,
            "full_oracle": round(full_oracle, 6),
            "reliable_order": rel_order,
            "reliable_curve": rel_curve,
        },
        "recommendation": {
            "models": recommended,
            "oracle": round(rec_oracle, 6),
            "full_oracle": round(full_oracle, 6),
            "oracle_saturation_k": saturation_k,
            "dropped_for_reliability": dropped_for_reliability,
            "rationale": _rationale(recommended, rec_oracle, full_oracle, saturation_k,
                                    dropped_for_reliability, per_cand),
        },
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nraw numbers written -> {out_path}", flush=True)


def _rationale(recommended, rec_oracle, full_oracle, saturation_k, dropped, per_cand) -> str:
    parts = [
        f"{saturation_k} model(s) reach within eps of the full-set oracle "
        f"({full_oracle:.3f}); recommending {len(recommended)} "
        f"(oracle {rec_oracle:.3f}) selected greedily by MARGINAL complementarity, "
        f"not individual accuracy."
    ]
    if dropped:
        parts.append(f"Dropped for reliability (errored/empty under load): {dropped}.")
    if len(recommended) > saturation_k:
        parts.append(
            f"Padded from {saturation_k} to {len(recommended)} for diversity/robustness "
            f"(the extra picks add ~0 marginal oracle)."
        )
    return " ".join(parts)


def _print_report(per_cand, cand_ids, greedy_all_curve, full_oracle, rel_curve,
                  recommended, rec_oracle, saturation_k, dropped, args, ledger, elapsed, aborted) -> None:
    print("\n" + "=" * 78, flush=True)
    print("PER-CANDIDATE RESULTS (sorted by accuracy)", flush=True)
    print("=" * 78, flush=True)
    hdr = f"{'id':<14}{'acc':>7}{'hits':>7}{'att':>6}{'fail':>6}{'empty':>7}{'failrt':>8}{'$ spent':>10}  reliable"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for cid in sorted(cand_ids, key=lambda c: (-per_cand[c]["accuracy"], c)):
        d = per_cand[cid]
        flag = "yes" if d["reliable"] else "NO (dropped)"
        print(f"{cid:<14}{d['accuracy']:>7.3f}{d['n_hit']:>7}{d['attempts']:>6}"
              f"{d['failures']:>6}{d['empty']:>7}{d['fail_rate']:>8.2f}{d['cost_usd']:>10.4f}  {flag}",
              flush=True)

    print("\n" + "=" * 78, flush=True)
    print(f"GREEDY MARGINAL-ORACLE ORDER (all candidates) — full-set oracle = {full_oracle:.3f}", flush=True)
    print("=" * 78, flush=True)
    print(f"{'#':>3}  {'added':<14}{'oracle':>9}{'marginal gain':>16}", flush=True)
    for e in greedy_all_curve:
        print(f"{e['step']:>3}  {e['added']:<14}{e['oracle']:>9.3f}{e['gain']:>16.3f}", flush=True)

    if rel_curve:
        print("\nGREEDY over RELIABLE-only candidates (used for the recommendation):", flush=True)
        print(f"{'#':>3}  {'added':<14}{'oracle':>9}{'marginal gain':>16}", flush=True)
        for e in rel_curve:
            mark = "  <= recommended" if e["added"] in recommended else ""
            print(f"{e['step']:>3}  {e['added']:<14}{e['oracle']:>9.3f}{e['gain']:>16.3f}{mark}", flush=True)

    print("\n" + "=" * 78, flush=True)
    print("RECOMMENDATION", flush=True)
    print("=" * 78, flush=True)
    print(f"  models ({len(recommended)}): {recommended}", flush=True)
    print(f"  recommended-set oracle: {rec_oracle:.3f}  (full-set oracle {full_oracle:.3f}, "
          f"saturates at {saturation_k} within eps={args.oracle_eps})", flush=True)
    if dropped:
        print(f"  dropped for reliability (>{args.fail_rate_gate:.0%} errored/empty): {dropped}", flush=True)
    print(f"  rationale: {_rationale(recommended, rec_oracle, full_oracle, saturation_k, dropped, per_cand)}", flush=True)

    print("\n" + "-" * 78, flush=True)
    note = " [ABORTED ON CAP — numbers are PARTIAL]" if aborted else ""
    print(f"TOTAL ${ledger.total_usd():.4f} | {len(ledger.records)} calls | {elapsed:.1f} min{note}", flush=True)


if __name__ == "__main__":
    main()
