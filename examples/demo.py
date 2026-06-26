"""Zero-key offline demo of both Fugu coordinators.

Runs the REAL LangGraph graphs (`run_trinity`, `run_conductor`) but with the
deterministic **mock seams** from `open_fugu.mock`, so it executes end-to-end with
**no API keys and no spend** — exactly what powers `fugu --demo` and the
network-free CI. The point is to show the control FLOW, not model intelligence;
the worker outputs are clearly labelled ``[mock …]``.

    python examples/demo.py

For the real thing, install keys (`cp .env.example .env`) and use the CLI:
    fugu route "<your problem>"      # TRINITY
    fugu conduct "<your problem>"    # Conductor
"""
from __future__ import annotations

from open_fugu.mock import (
    mock_conductor_fn,
    mock_conductor_worker_fn,
    mock_decide_fn,
    mock_trinity_worker_fn,
)
from open_fugu.scaffold.conductor import run_conductor
from open_fugu.scaffold.trinity_loop import run_trinity

PROBLEM = "A train travels 240 km at 80 km/h. How many hours does the trip take?"


def demo_trinity() -> None:
    """TRINITY: a cyclic loop that routes (model, role) each turn until ACCEPT."""
    print("=" * 70)
    print("TRINITY — cyclic 3-role loop (thinker / worker / verifier)")
    print("=" * 70)
    print(f"Problem: {PROBLEM}\n")

    trace: list[dict] = []
    final, accepted = run_trinity(
        PROBLEM,
        mock_decide_fn,
        worker_fn=mock_trinity_worker_fn,
        trace=trace,
        return_accepted=True,
    )

    print("Routing trace (turn → model · role):")
    for t in trace:
        flag = "  ← ACCEPT (loop terminates)" if t.get("accepted") else ""
        print(f"  turn {t['turn']}: model {t['model']} · {t['role']}{flag}")
    print(f"\nTerminated by verifier ACCEPT: {accepted}")
    print(f"Final answer:\n  {final}\n")


def demo_conductor() -> None:
    """Conductor: plan a workflow, then execute it with selective context routing."""
    print("=" * 70)
    print("CONDUCTOR — plan → execute (selective context graph, bounded recursion)")
    print("=" * 70)
    print(f"Problem: {PROBLEM}\n")

    plan = mock_conductor_fn(PROBLEM)
    print("Planned workflow:")
    for i, step in enumerate(plan.steps):
        access = list(step.access) or "—"
        print(f"  step {i}: model {step.model}, reads steps {access}\n           “{step.subtask}”")

    final = run_conductor(
        PROBLEM,
        conductor_fn=mock_conductor_fn,
        worker_fn=mock_conductor_worker_fn,
    )
    print(f"\nFinal answer (output of the last step):\n  {final}\n")


def main() -> None:
    print("\nopen-fugu — offline demo (mock workers, zero keys, zero spend)\n")
    demo_trinity()
    demo_conductor()
    print("(swap the mock seams for real models via the CLI: `fugu route` / `fugu conduct`)")


if __name__ == "__main__":
    main()
