"""LangGraph scaffolds: the Conductor (recursive) and TRINITY (cyclic tri-role) coordination graphs."""
from __future__ import annotations

from open_fugu.scaffold.conductor import (
    conductor_spec,
    default_conductor_fn,
    plan_problem,
    run_conductor,
)
from open_fugu.scaffold.executor import run_plan, run_workflow
from open_fugu.scaffold.plan import Plan, Step, parse_plan
from open_fugu.scaffold.prompts import (
    FEW_SHOT,
    build_conductor_prompt,
    build_few_shot,
    build_system_prompt,
)
from open_fugu.scaffold.trinity_loop import (
    extract_thought,
    is_accept,
    parse_thinker,
    role_prompt,
    run_trinity,
)

# NOTE: TRINITY's coordinator (trinity_head.TrinityCoordinator) needs torch, so
# it is NOT re-exported here — import it directly from open_fugu.scaffold.trinity_head
# when the [train] extra is installed. Everything above is torch-free.

__all__ = [
    # Conductor
    "Plan",
    "Step",
    "parse_plan",
    "run_plan",
    "run_workflow",
    "run_conductor",
    "plan_problem",
    "default_conductor_fn",
    "conductor_spec",
    "build_system_prompt",
    "build_few_shot",
    "build_conductor_prompt",
    "FEW_SHOT",
    # TRINITY (torch-free loop)
    "run_trinity",
    "is_accept",
    "role_prompt",
    "extract_thought",
    "parse_thinker",
]
