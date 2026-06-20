"""Difficulty filtering and domain-balanced sampling for POC data preparation.

Per _internal plan T1.3. NOTE: this difficulty filtering is OUR data-prep
choice, NOT a faithful replication of the paper — the paper curates problems
by hand for difficulty and diversity. We approximate "informative" difficulty
by running an injected solve_fn multiple times and keeping problems in the
middle of the solve-rate distribution.

Usage::

    split, report = prepare_poc(problems, solve_fn=my_model_fn, total=240)
"""
from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable

from open_fugu.data.schema import Problem, Split

# Type alias: given a Problem, returns True if the reference model solved it.
SolveFn = Callable[[Problem], bool]


def estimate_difficulty(
    problems: list[Problem],
    solve_fn: SolveFn,
    attempts: int = 4,
) -> dict[str, float]:
    """Return per-problem solve rates in [0, 1].

    Runs ``solve_fn`` ``attempts`` times per problem and averages the outcomes.
    A real ``solve_fn`` is a model call (stochastic by sampling temperature);
    repeated attempts estimate how reliably the reference model solves it.
    """
    rates: dict[str, float] = {}
    for problem in problems:
        hits = sum(int(solve_fn(problem)) for _ in range(attempts))
        rates[problem.id] = hits / attempts
    return rates


def filter_informative(
    problems: list[Problem],
    solve_rates: dict[str, float],
    easy_at: float = 1.0,
    hard_at: float = 0.0,
    drop_always: bool = True,
    drop_never: bool = True,
) -> list[Problem]:
    """Drop problems that are always or never solved.

    Problems whose solve rate equals ``easy_at`` are "too easy"; problems
    whose solve rate equals ``hard_at`` are "too hard / likely broken". Both
    are dropped by default (controlled by ``drop_always`` / ``drop_never``).
    Problems missing from ``solve_rates`` are kept.
    """
    kept: list[Problem] = []
    for p in problems:
        rate = solve_rates.get(p.id)
        if rate is None:
            kept.append(p)
            continue
        if drop_always and rate >= easy_at:
            continue
        if drop_never and rate <= hard_at:
            continue
        kept.append(p)
    return kept


def balance_and_sample(
    problems: list[Problem],
    total: int = 240,
    seed: int = 0,
) -> Split:
    """Return a domain-balanced sample of up to ``total`` problems.

    Distributes the ``total`` quota roughly equally across domains. When a
    domain has fewer problems than its share, the remainder is redistributed
    proportionally to domains that have surplus. Deterministic given ``seed``.
    """
    rng = random.Random(seed)

    # Group by domain, shuffle each group deterministically.
    by_domain: dict[str, list[Problem]] = defaultdict(list)
    for p in problems:
        by_domain[p.domain].append(p)
    for domain_list in by_domain.values():
        domain_list.sort(key=lambda p: p.id)   # stable ordering before shuffle
        rng.shuffle(domain_list)

    domains = sorted(by_domain)
    target = min(total, len(problems))

    # Round-robin draw across domains: keeps domains balanced, automatically
    # redistributes the quota of domains that run out, and caps at exactly
    # `target` (no over-sampling when target isn't divisible by #domains).
    pointers = {d: 0 for d in domains}
    sampled: list[Problem] = []
    while len(sampled) < target:
        progressed = False
        for d in domains:
            if len(sampled) >= target:
                break
            if pointers[d] < len(by_domain[d]):
                sampled.append(by_domain[d][pointers[d]])
                pointers[d] += 1
                progressed = True
        if not progressed:
            break

    return Split(name="poc_train", problems=sampled)


def difficulty_stats(solve_rates: dict[str, float]) -> str:
    """Return a readable summary of the solve-rate distribution."""
    if not solve_rates:
        return "No solve rates computed."

    rates = list(solve_rates.values())
    always = sum(1 for r in rates if r >= 1.0)
    never = sum(1 for r in rates if r <= 0.0)
    informative = len(rates) - always - never

    # Buckets: (0, 0.25], (0.25, 0.5], (0.5, 0.75], (0.75, 1.0)
    buckets = [0, 0, 0, 0]
    for r in rates:
        if r <= 0.0 or r >= 1.0:
            continue
        idx = min(int(r * 4), 3)   # maps (0,1) -> 0..3
        buckets[idx] += 1

    lines = [
        f"Total problems : {len(rates)}",
        f"Always solved  : {always}  (rate = 1.0, dropped as too easy)",
        f"Never solved   : {never}  (rate = 0.0, dropped as too hard / broken)",
        f"Informative    : {informative}",
        "",
        "Solve-rate histogram (informative only):",
        f"  (0.00, 0.25] : {buckets[0]:>4}",
        f"  (0.25, 0.50] : {buckets[1]:>4}",
        f"  (0.50, 0.75] : {buckets[2]:>4}",
        f"  (0.75, 1.00) : {buckets[3]:>4}",
    ]
    return "\n".join(lines)


def prepare_poc(
    problems: list[Problem],
    solve_fn: SolveFn,
    total: int = 240,
    attempts: int = 4,
    seed: int = 0,
) -> tuple[Split, str]:
    """Chain estimate → filter → balance_and_sample.

    Returns ``(split, stats_report)`` where ``split`` is a domain-balanced
    POC training split and ``stats_report`` is a human-readable summary from
    :func:`difficulty_stats`.
    """
    solve_rates = estimate_difficulty(problems, solve_fn, attempts=attempts)
    stats = difficulty_stats(solve_rates)
    informative = filter_informative(problems, solve_rates)
    split = balance_and_sample(informative, total=total, seed=seed)
    return split, stats
