"""TRINITY POC launcher — device-agnostic (CPU / MPS / CUDA via device.py).

Faithful STEP-1 replication (pure accuracy, NO cost term), accelerated with
candidate-parallelism so it is feasible on a single GPU:

  paper config : 20 gen x 32 pop x 16-problem batch (4-way mix) x replicas=1,
                 max_turns=5, full 8-model pool, worker cap 4096 @ temp 0.2.
  speed        : a pool of FUGU_REPLICAS coordinator replicas evaluates that many
                 candidates at once; each candidate fans its 16 problems across
                 FUGU_INNER worker threads. Effective API concurrency =
                 FUGU_REPLICAS * FUGU_INNER. On GPU a shared lock serializes the
                 (fast) decide() forwards for CUDA safety; the slow API calls
                 run fully in parallel.

Env knobs (tune on the box, watch the circuit breaker for 429s):
  FUGU_DEVICE   = cuda | mps | cpu     (default: auto-detect, CUDA on RunPod)
  FUGU_REPLICAS = candidates in flight (default 4; ~0.6GB GPU each in fp32)
  FUGU_INNER    = per-candidate batch concurrency (default 8)

Run from the repo root after `pip install -e .[train,direct]` and a populated .env:
  python scripts/run_trinity_poc.py
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np

from open_fugu.data.schema import Problem
from open_fugu.device import device_info, get_device
from open_fugu.pool import POOL
from open_fugu.scaffold.trinity_head import TrinityCoordinator
from open_fugu.training.trinity_cma import train_trinity
from open_fugu.workers.client import route_backend
from open_fugu.workers.concurrency import CircuitBreaker
from open_fugu.workers.cost import CostLedger

BATCH_PATH = Path(os.getenv("FUGU_BATCH", "data/poc_batch.jsonl"))
CKPT = "checkpoints/trinity_poc.npy"

GENERATIONS = int(os.getenv("FUGU_GENS", "20"))
# popsize: None -> train_trinity uses pycma's faithful λ=4+⌊3 ln N⌋ from OUR N.
POPSIZE = int(os.getenv("FUGU_POP")) if os.getenv("FUGU_POP") else None
MAX_TURNS = 5
N_REPLICAS = int(os.getenv("FUGU_REPLICAS", "4"))   # candidate-parallelism (coord pool)
INNER = int(os.getenv("FUGU_INNER", "8"))            # per-candidate batch concurrency
R_REP = int(os.getenv("FUGU_RREP", "1"))             # rollout repeats per candidate (paper: 16)


def load_batch(path: Path) -> list[Problem]:
    return [Problem.model_validate_json(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _heartbeat(ledger: CostLedger, breaker: CircuitBreaker, t0: float,
               stop: threading.Event, period: float = 60.0, or_cap: float = 0.0,
               direct_ids: frozenset = frozenset()) -> None:
    """Print a periodic pulse (calls / rate / total+OpenRouter cost / breaker).

    Mostly observability — reads counters. The one action: if `or_cap` (USD) is set and
    OpenRouter spend (every worker except the `direct_ids` ones) exceeds it, trip the
    breaker so the run aborts cleanly (per-gen checkpoint already saved) before the
    limited OpenRouter credit is exhausted. Direct (Anthropic/OpenAI) spend is uncapped.
    """
    last_n, last_t = 0, t0
    while not stop.wait(period):
        now = time.time()
        n = len(ledger.records)
        dt = now - last_t
        rate = (n - last_n) / dt * 60 if dt > 0 else 0.0
        total = ledger.total_usd()
        or_spend = sum(v["cost_usd"] for k, v in ledger.by_model().items()
                       if k not in direct_ids)
        print(
            f"[HB +{(now - t0) / 60:5.1f}m] calls={n} (+{n - last_n}, {rate:.0f}/min) "
            f"| cost=${total:.3f} (OR ${or_spend:.3f}) | breaker fails={breaker._total} "
            f"open={breaker.is_open}",
            flush=True,
        )
        if or_cap > 0 and or_spend > or_cap:
            print(f"[HB] !!! OPENROUTER CAP ${or_cap:.2f} EXCEEDED (OR spent ${or_spend:.2f}) "
                  f"-> tripping breaker to abort", flush=True)
            breaker._open = True
            return
        last_n, last_t = n, now


def main() -> None:
    problems = load_batch(BATCH_PATH)
    by_dom: dict[str, int] = {}
    for p in problems:
        by_dom[p.domain] = by_dom.get(p.domain, 0) + 1
    print("=== TRINITY POC (faithful, pure accuracy, candidate-parallel) ===")
    print(f"batch: {len(problems)} | domains {by_dom}")
    print(f"device: {device_info()} | replicas={N_REPLICAS} inner={INNER} "
          f"=> {N_REPLICAS * INNER}-wide API", flush=True)

    dev = get_device()
    pool = [TrinityCoordinator(device=dev) for _ in range(N_REPLICAS)]
    print(f"replicas ready | n_params {len(pool[0].get_params())}", flush=True)

    # Optional warm-start: load a prior checkpoint as the CMA-ES x0. Continues from a
    # previous run's best params; CMA step-size/covariance restart fresh, so it's a
    # warm-start, not an exact resume of the optimizer state.
    resume = os.getenv("FUGU_RESUME", "")
    if resume:
        vec = np.load(resume)
        pool[0].set_params(vec)
        print(f"RESUMED warm-start from {resume} (x0 = {len(vec)} params)", flush=True)

    reward_mode = os.getenv("FUGU_REWARD_MODE", "binary")
    print(
        f"generations={GENERATIONS} popsize={POPSIZE or 'auto(λ=4+⌊3lnN⌋)'} "
        f"R_rep={R_REP} max_turns={MAX_TURNS} | reward={reward_mode} "
        f"| shaping w_div={os.getenv('FUGU_W_DIV', '0.15')} "
        f"w_turn={os.getenv('FUGU_W_TURN', '0.10')}",
        flush=True,
    )
    ledger = CostLedger()
    breaker_thr = int(os.getenv("FUGU_BREAKER", "25"))
    or_cap = float(os.getenv("FUGU_OR_CAP", "0"))  # 0 = disabled; opt-in via env, no personal default baked in
    direct_ids = frozenset(w.id for w in POOL if route_backend(w) == "direct")
    breaker = CircuitBreaker(failure_threshold=breaker_thr)
    print(f"breaker: aborts on {breaker_thr} consecutive fails | "
          f"OpenRouter spend cap: {('$%.2f' % or_cap) if or_cap > 0 else 'disabled'} | "
          f"direct/uncapped={sorted(direct_ids)}", flush=True)
    t0 = time.time()
    stop_hb = threading.Event()
    hb = threading.Thread(
        target=_heartbeat,
        args=(ledger, breaker, t0, stop_hb, 60.0, or_cap, direct_ids),
        daemon=True,
    )
    hb.start()
    try:
        result = train_trinity(
            pool[0], problems,
            generations=GENERATIONS, popsize=POPSIZE, replicas=R_REP, max_turns=MAX_TURNS,
            worker_fn=None, ledger=ledger, max_workers=INNER, breaker=breaker,
            checkpoint_path=CKPT, coord_pool=pool, candidate_workers=N_REPLICAS,
        )
    finally:
        stop_hb.set()
    mins = (time.time() - t0) / 60

    print(f"\n=== DONE in {mins:.1f} min ===")
    print(f"best_acc: {result['best_accuracy']:.4f} | best_fitness: {result['best_fitness']:.4f} "
          f"| popsize={result['popsize']} num_params={result['num_params']}")
    print("acc  best/gen:", [round(h["best_acc"], 3) for h in result["acc_history"]])
    print("acc  mean/gen:", [round(h["mean_acc"], 3) for h in result["acc_history"]])
    print("fit  best/gen:", [round(-h["best_loss"], 3) for h in result["history"]])
    print("H/gen        :", [round(h["mean_entropy"], 3) for h in result["acc_history"]])
    print("T̄/gen        :", [round(h["mean_turns"], 2) for h in result["acc_history"]])
    print("roles/gen    :", [h["role_counts"] for h in result["acc_history"]])
    print("best role mix:", result["best_role_counts"])

    # --- GO/NO-GO gate readout (Phase D) -------------------------------------
    acc = [h["best_acc"] for h in result["acc_history"]]
    if not acc:
        print("\n=== GO/NO-GO ===\n  no generations completed — inspect the log/breaker.")
        print(f"checkpoint -> {CKPT}")
        return
    rises = len(acc) >= 2 and acc[-1] > acc[0]
    role_totals: dict = {}
    for h in result["acc_history"]:
        for r, c in h["role_counts"].items():
            role_totals[r] = role_totals.get(r, 0) + c
    thinker = role_totals.get("thinker", 0)
    verifier = role_totals.get("verifier", 0)
    total_roles = sum(role_totals.values()) or 1
    go = rises and thinker > 0 and verifier > 0
    print("\n=== GO/NO-GO ===")
    print(f"  best_acc rises ({acc[0]:.3f} -> {acc[-1]:.3f}): {rises}")
    print(f"  thinker used: {thinker} ({100*thinker/total_roles:.1f}%) | "
          f"verifier used: {verifier} ({100*verifier/total_roles:.1f}%)")
    print(f"  VERDICT: {'GO' if go else 'NO-GO (inspect curve + roles above)'}")
    print(ledger.report())
    print(f"TOTAL ${ledger.total_usd():.4f} | calls {len(ledger.records)} "
          f"| breaker_open={breaker.is_open} (failures={breaker._total})")
    print(f"checkpoint -> {CKPT}")


if __name__ == "__main__":
    main()
