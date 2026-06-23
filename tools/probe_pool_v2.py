"""Phase 1b pool probe (v2) — SCIENTIFIC selection by REALIZABLE domain-router margin.

WHY v2 (the v1 mistake, in one line): v1 selected by per-problem ORACLE — an
UNREACHABLE ceiling — and produced a DOMINATED pool (one generalist = 83% of the
oracle), which no trainable router can beat. v2 fixes the OBJECTIVE.

What we actually want: a pool where a TRAINABLE 0.6B coordinator beats the best
single worker. That needs TWO things, and we measure BOTH:
  (1) HEADROOM:    oracle - best_single must be large.
  (2) LEARNABILITY: the per-problem best model must be predictable from a feature
                    the coordinator can read — chiefly the DOMAIN.
So we select by the OUT-OF-SAMPLE DOMAIN-ROUTER MARGIN (2-fold):
      split each domain in half; pick each domain's best model on half A;
      measure on half B;  margin = domain_router_acc(B) - best_single_acc(B).
Maximize THIS (averaged over both folds), report oracle only as context.
  - domain-level => robust to per-problem noise,
  - domain-routing is the EASIEST policy to learn => conservative (if even this
    beats best_single out-of-sample, a trained coordinator plausibly can too),
  - out-of-sample => honest (no peeking).

Harness matches the eval/training WORKER BASELINE exactly: call_worker(SOLVE_SYS,
max_tokens=4096, temp=0.2) + verify() full-credit. Also measures per-model LATENCY
(p50/p90) so we drop slow / timeout-prone providers EMPIRICALLY (the "fast provider"
gate, from data not guesswork) and reliability (empty/error rate).

  PYTHONPATH=src .venv/bin/python scripts/probe_pool_v2.py --math 60 --code 60 --know 60

Selection-only: does NOT modify pool.py. Writes results/pool_probe_v2.json.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path

from open_fugu.data.schema import Problem
from open_fugu.eval.verify import verify
from open_fugu.pool import Tier, WorkerSpec
from open_fugu.workers.concurrency import CircuitBreaker, CircuitBreakerOpen, parallel_map
from open_fugu.workers.cost import CostLedger, call_worker

# Reuse the v1 probe-set builder + oracle helper (tested) — same sources/harness.
from probe_pool import build_probe, oracle, greedy_select, SOLVE_SYS, _FULL_CREDIT


def _c(cid: str, model: str, p_in: float, p_out: float, note: str) -> WorkerSpec:
    return WorkerSpec(id=cid, tier=Tier.OPEN, direct_provider=None, direct_model=None,
                      openrouter_model=model, price_in=p_in, price_out=p_out, note=note)


# Diverse-lineage candidates, all verified on OpenRouter, <=$0.20/1M out, no thinking
# variants. gpt-oss-20b is the REFERENCE (the v1 dominator) — kept so we can see
# whether the new candidates break its dominance. Prices $/1M (in, out) from the
# live catalog. Latency/reliability are MEASURED here (not assumed).
CANDIDATES: list[WorkerSpec] = [
    _c("deepseek-v4-flash",  "deepseek/deepseek-v4-flash",                 0.090, 0.180, "DeepSeek V4 Flash (general/math)"),
    _c("qwen3-30b-2507",     "qwen/qwen3-30b-a3b-instruct-2507",           0.048, 0.193, "Qwen3 30B-A3B Instruct (general MoE)"),
    _c("nemotron-3-nano",    "nvidia/nemotron-3-nano-30b-a3b",             0.050, 0.200, "NVIDIA Nemotron-3 Nano 30B (reasoning)"),
    _c("gemma-3-27b",        "google/gemma-3-27b-it",                      0.080, 0.160, "Google Gemma 3 27B (code/general)"),
    _c("mistral-3.2-24b",    "mistralai/mistral-small-3.2-24b-instruct",   0.075, 0.200, "Mistral Small 3.2 24B (general)"),
    _c("phi-4",              "microsoft/phi-4",                            0.070, 0.140, "Microsoft Phi-4 (math/reasoning)"),
    _c("arcee-trinity-mini", "arcee-ai/trinity-mini",                      0.045, 0.150, "Arcee Trinity Mini (general)"),
    _c("gpt-oss-20b",        "openai/gpt-oss-20b",                         0.029, 0.140, "OpenAI gpt-oss-20b — REFERENCE (v1 dominator)"),
]
CANDIDATES_BY_ID = {c.id: c for c in CANDIDATES}

LATENCY_GATE_S = float(os.getenv("FUGU_PROBE_LATENCY_GATE", "120"))  # p90 above this => too slow for the pool
FAIL_GATE = float(os.getenv("FUGU_PROBE_FAIL_GATE", "0.15"))


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    i = min(len(s) - 1, int(q * (len(s) - 1) + 0.5))
    return s[i]


def acc_on(cid: str, pids: list[str], hits: dict[str, dict[str, float]]) -> float:
    if not pids:
        return 0.0
    return sum(hits[cid].get(p, 0.0) for p in pids) / len(pids)


def domain_router_margin(usable: list[str], dom_pids: dict[str, list[str]],
                         hits: dict[str, dict[str, float]]) -> dict:
    """2-fold out-of-sample domain-router margin.

    For each fold (select-half, test-half): per domain pick the model with the
    best accuracy on the select-half; route test-half problems by domain to that
    model; compare to the best single model measured on the SAME test-half.
    Returns averaged margin + per-fold detail + the full-set domain winners.
    """
    # deterministic per-domain 50/50 split by sorted id (even -> A, odd -> B)
    A: dict[str, list[str]] = {}; B: dict[str, list[str]] = {}
    for d, pids in dom_pids.items():
        sp = sorted(pids)
        A[d] = sp[0::2]; B[d] = sp[1::2]

    def best_per_domain(sel: dict[str, list[str]]) -> dict[str, str]:
        out = {}
        for d, pids in sel.items():
            if not pids:
                continue
            out[d] = max(usable, key=lambda c: (acc_on(c, pids, hits), -CANDIDATES.index(CANDIDATES_BY_ID[c])))
        return out

    def evaluate(domain_best: dict[str, str], tst: dict[str, list[str]]) -> tuple[float, float]:
        all_tst = [p for d in tst for p in tst[d]]
        if not all_tst:
            return 0.0, 0.0
        # domain-router accuracy on the test half
        hit = 0.0
        for d, pids in tst.items():
            m = domain_best.get(d)
            if m is None:
                continue
            hit += sum(hits[m].get(p, 0.0) for p in pids)
        router = hit / len(all_tst)
        best_single = max(acc_on(c, all_tst, hits) for c in usable)
        return router, best_single

    db1 = best_per_domain(A); r1, b1 = evaluate(db1, B)   # select A, test B
    db2 = best_per_domain(B); r2, b2 = evaluate(db2, A)   # select B, test A
    margin = ((r1 - b1) + (r2 - b2)) / 2.0
    full_db = best_per_domain({d: sorted(p) for d, p in dom_pids.items()})
    return {
        "cv_margin": margin,
        "fold1": {"select": "A", "domain_best": db1, "router_acc": r1, "best_single": b1, "margin": r1 - b1},
        "fold2": {"select": "B", "domain_best": db2, "router_acc": r2, "best_single": b2, "margin": r2 - b2},
        "full_set_domain_best": full_db,
        "recommended_pool": sorted(set(full_db.values())),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 1b probe v2 — realizable domain-router margin selection.")
    ap.add_argument("--math", type=int, default=60)
    ap.add_argument("--code", type=int, default=60)
    ap.add_argument("--know", type=int, default=60)
    ap.add_argument("--candidates", type=str, default="")
    ap.add_argument("--max-workers", type=int, default=14)
    ap.add_argument("--exclude-batch", type=str, default="data/mini_batch.jsonl",
                    help="exclude these problem ids (training batch) for disjointness")
    ap.add_argument("--out", type=str, default="results/pool_probe_v2.json")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    from open_fugu.pool import POOL_BY_ID

    selected = list(CANDIDATES)
    if args.candidates.strip():
        wanted = [c.strip() for c in args.candidates.split(",") if c.strip()]
        selected = [CANDIDATES_BY_ID[c] for c in wanted]
    POOL_BY_ID.update({c.id: c for c in selected})
    cand_ids = [c.id for c in selected]

    cap = float(os.getenv("FUGU_PROBE_CAP", "2.0"))
    print("\n=== PHASE 1b POOL PROBE v2 (domain-router margin selection) ===", flush=True)
    print(f"candidates: {cand_ids}", flush=True)
    print(f"per-domain: math={args.math} code={args.code} know={args.know} | "
          f"max_workers={args.max_workers} | cap=${cap:.2f} | "
          f"gates: fail<={FAIL_GATE:.0%} p90_latency<={LATENCY_GATE_S:.0f}s", flush=True)

    probe, composition = build_probe({"math": args.math, "code": args.code, "knowledge": args.know})
    if not probe:
        raise SystemExit("probe set empty — check loaders/HF auth.")
    # exclude the training batch ids for disjointness
    excl: set[str] = set()
    bp = Path(args.exclude_batch)
    if bp.exists():
        for l in bp.read_text().splitlines():
            if l.strip():
                try:
                    excl.add(Problem.model_validate_json(l).id)
                except Exception:
                    pass
    before = len(probe)
    probe = [p for p in probe if p.id not in excl]
    print(f"probe set: {len(probe)} problems (excluded {before-len(probe)} training-batch ids)", flush=True)
    by_dom_count: dict[str, int] = defaultdict(int)
    for p in probe:
        by_dom_count[p.domain] += 1
    print("  by domain:", dict(by_dom_count), flush=True)

    # ---- score every (candidate, problem) with LATENCY ----
    ledger = CostLedger()
    breaker = CircuitBreaker(failure_threshold=10_000)
    results: list[dict] = []
    lock = threading.Lock()

    def run_one(item):
        cid, problem = item
        t0 = time.time()
        rec = call_worker(cid, problem.as_prompt(), system=SOLVE_SYS, ledger=ledger)
        dt = time.time() - t0
        text = rec.text or ""
        hit = 1.0 if float(verify(problem, text)) >= _FULL_CREDIT else 0.0
        d = {"cid": cid, "pid": problem.id, "domain": problem.domain, "hit": hit,
             "empty": not text.strip(), "error": False, "latency": dt}
        with lock:
            results.append(d)
        return d

    def on_error(item):
        cid, problem = item
        d = {"cid": cid, "pid": problem.id, "domain": problem.domain, "hit": 0.0,
             "empty": False, "error": True, "latency": float("nan")}
        with lock:
            results.append(d)
        return d

    tasks = [(cid, p) for cid in cand_ids for p in probe]
    print(f"\nscoring {len(cand_ids)} x {len(probe)} = {len(tasks)} calls ...", flush=True)
    stop = threading.Event(); t0 = time.time()

    def watch():
        while not stop.wait(15.0):
            c = ledger.total_usd()
            print(f"[probe +{(time.time()-t0)/60:.1f}m] {len(ledger.records)}/{len(tasks)} calls | ${c:.4f}/{cap:.2f}", flush=True)
            if cap > 0 and c > cap:
                print(f"!!! CAP ${cap:.2f} exceeded -> abort", flush=True); breaker._open = True; return

    threading.Thread(target=watch, daemon=True).start()
    aborted = False
    try:
        parallel_map(run_one, tasks, max_workers=args.max_workers, breaker=breaker, on_error=on_error)
    except CircuitBreakerOpen as exc:
        aborted = True
        print(f"\n[probe] ABORTED EARLY: {exc}", flush=True)
    finally:
        stop.set()
    elapsed = (time.time() - t0) / 60.0

    # ---- aggregate: overall + per-domain acc, reliability, latency ----
    domains = sorted(by_dom_count)
    hits: dict[str, dict[str, float]] = {cid: {} for cid in cand_ids}
    per: dict[str, dict] = {}
    for cid in cand_ids:
        rows = [r for r in results if r["cid"] == cid]
        for r in rows:
            hits[cid][r["pid"]] = r["hit"]
        att = len(rows)
        lat = [r["latency"] for r in rows if r["latency"] == r["latency"]]  # drop nan
        bad = sum(1 for r in rows if r["error"] or r["empty"])
        per[cid] = {
            "model": CANDIDATES_BY_ID[cid].openrouter_model,
            "acc": round(sum(r["hit"] for r in rows) / att, 4) if att else 0.0,
            "by_domain": {d: round(acc_on(cid, [r["pid"] for r in rows if r["domain"] == d], hits), 4) for d in domains},
            "attempts": att, "fail_empty": bad,
            "fail_rate": round(bad / att, 4) if att else 1.0,
            "lat_p50": round(_pct(lat, 0.50), 1), "lat_p90": round(_pct(lat, 0.90), 1),
            "reliable": att > 0 and (bad / att) <= FAIL_GATE,
            "fast": _pct(lat, 0.90) <= LATENCY_GATE_S if lat else False,
            "note": CANDIDATES_BY_ID[cid].note,
        }

    ran = [c for c in cand_ids if per[c]["attempts"] > 0]
    usable = [c for c in ran if per[c]["reliable"] and per[c]["fast"]]
    dom_pids = {d: [p.id for p in probe if p.domain == d] for d in domains}

    # ---- the SCIENTIFIC selection: domain-router margin (usable only) ----
    dr = domain_router_margin(usable, dom_pids, hits) if usable else {}
    # context: oracle + best_single over usable, and the OLD oracle-greedy pick
    all_pids = [p.id for p in probe]
    full_oracle = oracle(usable, all_pids, hits) if usable else 0.0
    best_single = max((per[c]["acc"] for c in usable), default=0.0)
    old_style_order, old_curve = greedy_select(usable, all_pids, hits, {c: per[c]["acc"] for c in usable}) if usable else ([], [])

    _report(per, cand_ids, domains, usable, dr, full_oracle, best_single, old_style_order,
            ledger, elapsed, aborted)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "meta": {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "aborted": aborted, "elapsed_min": round(elapsed, 2),
                 "cost_usd": round(ledger.total_usd(), 4), "calls": len(ledger.records),
                 "fail_gate": FAIL_GATE, "latency_gate_s": LATENCY_GATE_S, "counts": {"math": args.math, "code": args.code, "know": args.know}},
        "candidates": per,
        "usable": usable,
        "selection_domain_router": dr,
        "context": {"full_oracle_usable": round(full_oracle, 4), "best_single_usable": round(best_single, 4),
                    "old_style_oracle_greedy_order": old_style_order},
        "score_matrix": {cid: hits[cid] for cid in cand_ids},
    }, indent=2))
    print(f"\nwritten -> {args.out}", flush=True)


def _report(per, cand_ids, domains, usable, dr, full_oracle, best_single, old_order, ledger, elapsed, aborted):
    print("\n" + "=" * 86, flush=True)
    print("PER-CANDIDATE (acc overall + per domain, reliability, latency)", flush=True)
    print("=" * 86, flush=True)
    hdr = f"{'id':<19}{'acc':>6}" + "".join(f"{d[:5]:>7}" for d in domains) + f"{'fail%':>7}{'p50s':>7}{'p90s':>7}  use"
    print(hdr, flush=True); print("-" * len(hdr), flush=True)
    for cid in sorted(cand_ids, key=lambda c: -per[c]["acc"]):
        d = per[cid]
        use = "yes" if cid in usable else ("slow" if d["reliable"] and not d["fast"] else "DROP")
        print(f"{cid:<19}{d['acc']:>6.3f}" + "".join(f"{d['by_domain'].get(dm,0):>7.3f}" for dm in domains)
              + f"{100*d['fail_rate']:>7.1f}{d['lat_p50']:>7.1f}{d['lat_p90']:>7.1f}  {use}", flush=True)

    print("\n" + "=" * 86, flush=True)
    print("SELECTION — REALIZABLE DOMAIN-ROUTER MARGIN (2-fold, out-of-sample)  [the right metric]", flush=True)
    print("=" * 86, flush=True)
    if not dr:
        print("  no usable candidates — cannot select.", flush=True)
    else:
        print(f"  full-set domain winners: { {d: m for d, m in dr['full_set_domain_best'].items()} }", flush=True)
        for f in ("fold1", "fold2"):
            fo = dr[f]
            print(f"  {f} (select {fo['select']}): router {fo['router_acc']:.3f} vs best_single {fo['best_single']:.3f}"
                  f"  -> margin {fo['margin']:+.3f}  | winners {fo['domain_best']}", flush=True)
        print(f"\n  >>> CV realizable margin = {dr['cv_margin']:+.3f}  "
              f"(>0 means a DOMAIN router beats the best single worker out-of-sample)", flush=True)
        print(f"  >>> RECOMMENDED POOL (distinct domain winners): {dr['recommended_pool']}", flush=True)
    print(f"\n  context: best_single(usable)={best_single:.3f}  per-problem oracle(usable)={full_oracle:.3f}", flush=True)
    print(f"  (v1-style oracle-greedy would have picked, in order: {old_order})", flush=True)
    note = " [ABORTED ON CAP — PARTIAL]" if aborted else ""
    print(f"\nTOTAL ${ledger.total_usd():.4f} | {len(ledger.records)} calls | {elapsed:.1f} min{note}", flush=True)


if __name__ == "__main__":
    main()
