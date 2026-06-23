"""Phase-8 eval — TRINITY coordinator vs its own worker pool, on held-out data.

Faithful-to-the-paper core comparison: the trained 0.6B coordinator (loaded from a
checkpoint) is run on held-out problems and scored against (a) each individual
worker in its pool run solo, and (b) the per-question-best ORACLE upper bound
(correct if ANY worker is correct). We also report average calls + $ per problem
(efficiency), in-distribution and zero-shot OOD tracks separately.

NOTE on fidelity: the paper's pool contains frontier models (GPT-5/Gemini/Claude),
so "beat every worker" there means beating the frontier. OUR pool is all-cheap
open models, so this demonstrates the METHOD (adaptive task-aware routing learns
and beats its pool members + closes toward the oracle), not a SOTA number.

Held-out is built disjoint from training by EXCLUDING the exact training problem
ids (read from the training batch) for in-distribution sources, and by using
never-trained sources for the zero-shot OOD track.

Runs locally on CPU (coordinator inference is light; the job is API-bound).

Env knobs:
  FUGU_CKPT        checkpoint to load (default checkpoints/trinity_poc_full.npy)
  FUGU_TRAIN_BATCH training batch whose ids we exclude (default data/full_batch.jsonl)
  FUGU_EVAL_OOD    comma OOD sources (default gpqa_diamond,aime,bigcodebench)
  FUGU_EVAL_PER    per-source in-distribution held-out count (default 40)
  FUGU_EVAL_PER_OOD per-source OOD count (default 0 = all available)
  FUGU_DEVICE      cpu|mps|cuda (default cpu)
  FUGU_EVAL_WORKERS concurrency (default 12)
  FUGU_OR_CAP      $ safety cap; trips abort (default 20)
  FUGU_EVAL_OUT    results JSON (default eval_results.json)
  FUGU_EVAL_TRACE  routing trace JSONL (default results/eval_trace.jsonl)
  FUGU_BUILD_ONLY  =1 build+report held-out, then exit (no API spend)

  python scripts/run_eval.py
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from open_fugu.data.loaders import load as load_source
from open_fugu.data.schema import Problem
from open_fugu.eval.verify import verify
from open_fugu.pool import POOL
from open_fugu.scaffold.trinity_head import TrinityCoordinator
from open_fugu.scaffold.trinity_loop import run_trinity
from open_fugu.workers.concurrency import CircuitBreaker, parallel_map
from open_fugu.workers.cost import CostLedger, call_worker

CKPT = os.getenv("FUGU_CKPT", "checkpoints/trinity_poc_full.npy")
TRAIN_BATCH = Path(os.getenv("FUGU_TRAIN_BATCH", "data/full_batch.jsonl"))
OOD_SOURCES = [s.strip() for s in os.getenv("FUGU_EVAL_OOD", "gpqa_diamond,aime,bigcodebench").split(",") if s.strip()]
PER = int(os.getenv("FUGU_EVAL_PER", "40"))
PER_OOD = int(os.getenv("FUGU_EVAL_PER_OOD", "0"))  # 0 = all available
DEVICE = os.getenv("FUGU_DEVICE", "cpu")
EVAL_WORKERS = int(os.getenv("FUGU_EVAL_WORKERS", "12"))
OR_CAP = float(os.getenv("FUGU_OR_CAP", "20"))
OUT = Path(os.getenv("FUGU_EVAL_OUT", "eval_results.json"))
TRACE_OUT = Path(os.getenv("FUGU_EVAL_TRACE", "results/eval_trace.jsonl"))
BUILD_ONLY = os.getenv("FUGU_BUILD_ONLY", "") == "1"

WORKER_IDS = [w.id for w in POOL]
SOLVE_SYS = (
    "You are solving a single problem. Work through it and then state the final "
    "answer clearly (for multiple choice, give the letter; for math, box the result; "
    "for code, return a complete code block)."
)


def build_heldout() -> tuple[list[Problem], list[Problem]]:
    """Return (in_distribution, ood) held-out problems, disjoint from training."""
    train = [Problem.model_validate_json(l) for l in TRAIN_BATCH.read_text().splitlines() if l.strip()]
    train_ids = {p.id for p in train}
    indist_sources = sorted({p.source for p in train})
    print(f"training: {len(train)} problems | in-dist sources {indist_sources} "
          f"| {len(train_ids)} ids to exclude", flush=True)

    indist: list[Problem] = []
    for src in indist_sources:
        pool = load_source(src, limit=PER + len(train_ids) + 32)  # pad so >=PER survive exclusion
        fresh = [p for p in pool if p.id not in train_ids][:PER]
        print(f"  in-dist {src:<14} pulled {len(pool):>4} -> {len(fresh)} held-out (disjoint)", flush=True)
        indist.extend(fresh)

    ood: list[Problem] = []
    for src in OOD_SOURCES:
        try:
            pool = load_source(src, limit=PER_OOD if PER_OOD > 0 else None)
        except Exception as exc:  # gated/unavailable source — report and skip
            print(f"  OOD {src:<14} SKIPPED: {type(exc).__name__}: {exc}", flush=True)
            continue
        ood.extend(pool)
        print(f"  OOD {src:<14} loaded {len(pool)}", flush=True)

    # sanity: zero overlap with training
    overlap = {p.id for p in indist + ood} & train_ids
    assert not overlap, f"held-out overlaps training: {sorted(overlap)[:5]}"
    return indist, ood


def main() -> None:
    indist, ood = build_heldout()
    tracks = {"in-dist": indist, "OOD": ood}
    total = len(indist) + len(ood)
    print(f"\nheld-out: in-dist={len(indist)} OOD={len(ood)} (total {total})", flush=True)
    if BUILD_ONLY or total == 0:
        if total == 0:
            print("no held-out problems built — check loaders/auth.", flush=True)
        return

    coord = TrinityCoordinator(device=DEVICE)
    coord.set_params(np.load(CKPT))
    print(f"coordinator loaded ({DEVICE}) from {CKPT} | pool {WORKER_IDS}", flush=True)

    # one (problem, kind) task per coordinator + per worker; flat for max API overlap
    ledger = CostLedger()          # global, for the spend cap
    done = {"n": 0}
    lock = threading.Lock()
    breaker = CircuitBreaker(failure_threshold=10_000)  # high: a worker failure shouldn't abort eval
    t0 = time.time()

    def watch() -> None:
        while not stop.wait(15.0):
            with lock:
                n = done["n"]
            c = ledger.total_usd()
            print(f"[eval +{(time.time()-t0)/60:.1f}m] {n} tasks done | cost ${c:.3f}", flush=True)
            if OR_CAP > 0 and c > OR_CAP:
                print(f"!!! CAP ${OR_CAP:.2f} exceeded (${c:.2f}) -> aborting", flush=True)
                breaker._open = True
                return

    results: list[dict] = []
    traces: list[dict] = []
    stop = threading.Event()
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        for track, problems in tracks.items():
            if not problems:
                continue
            tasks = ([(p, "coord") for p in problems]
                     + [(p, wid) for p in problems for wid in WORKER_IDS])

            def score_and_track(item: tuple[Problem, str]) -> dict:
                local = CostLedger()
                problem, kind = item
                if kind == "coord":
                    turns: list[dict] = []
                    ans = run_trinity(problem.as_prompt(), coord.decide, ledger=local, max_turns=5, trace=turns)
                    route = [{"turn": t["turn"], "model": POOL[t["model"]].id, "role": t["role"],
                              "accepted": t["accepted"]} for t in turns]
                    with lock:
                        traces.append({"track": track, "id": problem.id, "source": problem.source,
                                       "domain": problem.domain, "n_turns": len(route),
                                       "accepted": any(t["accepted"] for t in route),
                                       "route": route, "final": ans[:500]})
                else:
                    ans = call_worker(kind, problem.as_prompt(), system=SOLVE_SYS, ledger=local).text
                sc = float(verify(problem, ans))
                for rec in local.records:
                    ledger.add(rec)
                with lock:
                    done["n"] += 1
                return {"track": track, "id": problem.id, "source": problem.source,
                        "domain": problem.domain, "kind": kind, "score": sc,
                        "calls": len(local.records), "cost": local.total_usd()}

            track_res = parallel_map(
                score_and_track, tasks, max_workers=EVAL_WORKERS, breaker=breaker,
                on_error=lambda item: {"track": track, "id": item[0].id, "source": item[0].source,
                                       "domain": item[0].domain, "kind": item[1], "score": 0.0,
                                       "calls": 0, "cost": 0.0, "error": True},
            )
            results.extend(track_res)
            print(f"track '{track}' done ({len(problems)} problems)", flush=True)
    finally:
        stop.set()

    report(results, tracks)
    OUT.write_text(json.dumps(results, indent=2))
    TRACE_OUT.parent.mkdir(parents=True, exist_ok=True)
    TRACE_OUT.write_text("\n".join(json.dumps(t) for t in traces) + ("\n" if traces else ""))
    print(f"routing trace -> {TRACE_OUT} ({len(traces)} coord problems)", flush=True)
    print(f"\nTOTAL ${ledger.total_usd():.4f} | calls {len(ledger.records)} "
          f"| {(time.time()-t0)/60:.1f} min | results -> {OUT}", flush=True)


def _acc(rows: list[dict]) -> float:
    return sum(r["score"] for r in rows) / len(rows) if rows else 0.0


def report(results: list[dict], tracks: dict) -> None:
    """Print coordinator vs each worker vs oracle, per track + overall."""
    for track in tracks:
        rows = [r for r in results if r["track"] == track]
        if not rows:
            continue
        probs = sorted({r["id"] for r in rows})
        print(f"\n========== {track}  ({len(probs)} problems) ==========")
        # coordinator
        coord_rows = [r for r in rows if r["kind"] == "coord"]
        coord_acc = _acc(coord_rows)
        coord_calls = np.mean([r["calls"] for r in coord_rows]) if coord_rows else 0
        # workers
        line = []
        worker_acc = {}
        for wid in WORKER_IDS:
            wr = [r for r in rows if r["kind"] == wid]
            worker_acc[wid] = _acc(wr)
        # oracle: per-problem max over workers
        oracle_scores = []
        for pid in probs:
            ws = [r["score"] for r in rows if r["id"] == pid and r["kind"] in WORKER_IDS]
            oracle_scores.append(max(ws) if ws else 0.0)
        oracle_acc = float(np.mean(oracle_scores)) if oracle_scores else 0.0
        best_worker = max(worker_acc, key=worker_acc.get) if worker_acc else "-"

        print(f"  {'COORDINATOR':<22} acc {coord_acc:.3f}   (avg {coord_calls:.1f} calls/problem)")
        print(f"  {'ORACLE (per-Q-best)':<22} acc {oracle_acc:.3f}   [upper bound]")
        print(f"  {'best single worker':<22} acc {worker_acc.get(best_worker,0):.3f}   ({best_worker})")
        print(f"  {'-- all workers --':<22}")
        for wid in sorted(worker_acc, key=worker_acc.get, reverse=True):
            mark = "  <- beats coord" if worker_acc[wid] > coord_acc else ""
            print(f"     {wid:<19} acc {worker_acc[wid]:.3f}{mark}")
        verdict = "BEATS every worker" if coord_acc >= max(worker_acc.values(), default=0) else "does NOT beat best worker"
        print(f"  => coordinator {verdict} (coord {coord_acc:.3f} vs best {worker_acc.get(best_worker,0):.3f})")


if __name__ == "__main__":
    main()
