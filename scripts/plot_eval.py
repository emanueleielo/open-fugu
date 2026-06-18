"""Summarize + plot a Phase-8 eval run (output of scripts/run_eval.py).

Reads the eval results JSON (one record per (problem, kind), where kind is
"coord" or a worker id) and renders, per track (in-distribution / OOD):
the coordinator's accuracy against each individual pool worker and the
per-question-best ORACLE upper bound — the faithful "does the coordinator beat
every worker in its pool?" comparison from arXiv 2512.04695.

Outputs a grouped bar chart (PNG) and prints a markdown summary table.

  python scripts/plot_eval.py [results.json] [out.png]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # headless: write a file, never open a window
import matplotlib.pyplot as plt

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "results/eval_results.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/eval_summary.png"


def summarize(rows: list[dict]) -> dict:
    """Per track: coordinator acc, each worker's acc, and the oracle upper bound."""
    tracks: dict[str, dict] = {}
    by_track = defaultdict(list)
    for r in rows:
        by_track[r["track"]].append(r)

    for track, trows in by_track.items():
        kinds = defaultdict(lambda: [0.0, 0])  # kind -> [sum_score, n]
        per_problem_worker: dict[str, list[float]] = defaultdict(list)
        for r in trows:
            kinds[r["kind"]][0] += r["score"]
            kinds[r["kind"]][1] += 1
            if r["kind"] != "coord":
                per_problem_worker[r["id"]].append(r["score"])
        acc = {k: (s / n if n else 0.0) for k, (s, n) in kinds.items()}
        oracle = (
            sum(max(v) for v in per_problem_worker.values()) / len(per_problem_worker)
            if per_problem_worker else 0.0
        )
        n_problems = len({r["id"] for r in trows})
        coord_calls = (
            sum(r["calls"] for r in trows if r["kind"] == "coord")
            / max(1, sum(1 for r in trows if r["kind"] == "coord"))
        )
        tracks[track] = {
            "coord": acc.get("coord", 0.0),
            "oracle": oracle,
            "workers": {k: v for k, v in acc.items() if k != "coord"},
            "n_problems": n_problems,
            "coord_calls": coord_calls,
        }
    return tracks


def print_markdown(tracks: dict) -> None:
    for track, t in tracks.items():
        workers = sorted(t["workers"].items(), key=lambda kv: kv[1], reverse=True)
        best_id, best_acc = workers[0]
        verdict = "BEATS every worker" if t["coord"] >= best_acc else f"loses to {best_id}"
        print(f"\n### {track}  ({t['n_problems']} problems)")
        print(f"- **coordinator**: {t['coord']:.3f}  ({t['coord_calls']:.1f} calls/problem) — {verdict}")
        print(f"- oracle (upper bound): {t['oracle']:.3f}")
        print(f"- best single worker: {best_acc:.3f} ({best_id})")
        for wid, a in workers:
            print(f"    - {wid}: {a:.3f}")


def plot(tracks: dict, out: str) -> None:
    fig, axes = plt.subplots(1, len(tracks), figsize=(7 * len(tracks), 5), squeeze=False)
    for ax, (track, t) in zip(axes[0], tracks.items()):
        workers = sorted(t["workers"].items(), key=lambda kv: kv[1], reverse=True)
        labels = ["COORD", "ORACLE"] + [w for w, _ in workers]
        vals = [t["coord"], t["oracle"]] + [a for _, a in workers]
        colors = ["#2563eb", "#9ca3af"] + [
            "#ef4444" if a > t["coord"] else "#86efac" for _, a in workers
        ]
        bars = ax.bar(labels, vals, color=colors)
        ax.axhline(t["coord"], color="#2563eb", ls="--", lw=1, alpha=0.6)
        ax.set_title(f"{track}  ({t['n_problems']} problems)\ncoord {t['coord']:.3f} · oracle {t['oracle']:.3f}")
        ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=45)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)
    fig.suptitle("TRINITY coordinator vs pool workers vs oracle (Phase-8 held-out)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nchart -> {out}")


def main() -> None:
    rows = json.load(open(RESULTS))
    tracks = summarize(rows)
    print_markdown(tracks)
    plot(tracks, OUT)


if __name__ == "__main__":
    main()
