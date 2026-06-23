"""GPU pre-flight smoke — run this ON the RunPod box BEFORE the full POC.

Confirms CUDA works end-to-end with the candidate-parallel stack and measures a
real per-generation time so the full-POC duration can be extrapolated before
committing. Tiny + cheap (a few cents, a couple of minutes).

  python scripts/gpu_smoke.py
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from open_fugu.data.schema import Problem
from open_fugu.device import device_info, get_device
from open_fugu.scaffold.trinity_head import TrinityCoordinator
from open_fugu.training.trinity_cma import train_trinity
from open_fugu.workers.concurrency import CircuitBreaker
from open_fugu.workers.cost import CostLedger

BATCH_PATH = Path("data/poc_batch.jsonl")
N_REPLICAS = int(os.getenv("FUGU_REPLICAS", "4"))
INNER = int(os.getenv("FUGU_INNER", "8"))
SMOKE_POP = 8       # one short generation
SMOKE_BATCH = 8     # 2 per domain (math/knowledge/code/reasoning)


def load_smoke_batch() -> list[Problem]:
    probs = [Problem.model_validate_json(l) for l in BATCH_PATH.read_text().splitlines() if l.strip()]
    out, per = [], {}
    for p in probs:  # 2 per domain, preserving the 4-way mix
        if per.get(p.domain, 0) < 2:
            out.append(p)
            per[p.domain] = per.get(p.domain, 0) + 1
    return out


def main() -> None:
    print(f"device: {device_info()} | replicas={N_REPLICAS} inner={INNER} "
          f"=> {N_REPLICAS * INNER}-wide API", flush=True)
    problems = load_smoke_batch()
    print(f"smoke batch: {len(problems)} | {[(p.domain) for p in problems]}", flush=True)

    dev = get_device()
    pool = [TrinityCoordinator(device=dev) for _ in range(N_REPLICAS)]
    print(f"replicas ready | n_params {len(pool[0].get_params())}", flush=True)

    ledger = CostLedger()
    breaker = CircuitBreaker()
    t0 = time.time()
    result = train_trinity(
        pool[0], problems,
        generations=1, popsize=SMOKE_POP, replicas=1, max_turns=5,
        worker_fn=None, ledger=ledger, max_workers=INNER, breaker=breaker,
        checkpoint_path="checkpoints/gpu_smoke.npy",
        coord_pool=pool, candidate_workers=N_REPLICAS,
    )
    gen_s = time.time() - t0

    # Full POC = 20 gen x 32 pop; this smoke = 1 gen x SMOKE_POP. Scale per candidate.
    per_candidate = gen_s / SMOKE_POP
    full_min = per_candidate * 32 * 20 / 60
    print(f"\n1 gen ({SMOKE_POP} cand) in {gen_s:.1f}s | ${ledger.total_usd():.4f} "
          f"| calls {len(ledger.records)} | best_acc {result['best_accuracy']:.3f} "
          f"| breaker_open={breaker.is_open}")
    print(f"~{per_candidate:.1f}s/candidate -> full POC (20x32) ~= {full_min:.0f} min "
          f"(~${ledger.total_usd() / (SMOKE_POP) * 32 * 20:.2f} est)")
    print("SMOKE OK — safe to launch scripts/run_trinity_poc.py"
          if not breaker.is_open else "SMOKE TRIPPED BREAKER — lower FUGU_REPLICAS/FUGU_INNER")


if __name__ == "__main__":
    main()
