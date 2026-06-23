"""Build normalized dataset splits from registered benchmark loaders.

Usage:
    python -m open_fugu.data.build [--sources s1,s2,...] [--limit N] [--out PATH]

Raw datasets are NEVER redistributed — only the normalized JSONL written to the
gitignored `data/` directory at runtime.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from open_fugu.config import REPO_ROOT
from open_fugu.data import loaders
from open_fugu.data.schema import Problem, Split

# Default data output directory (gitignored by .gitignore: data/)
_DATA_DIR = REPO_ROOT / "data"

# POC mix: 3 training domains — math, code, knowledge (RLPR dropped: free-form not rule-verifiable)
_DEFAULT_SOURCES = ["math500", "mmlu", "livecodebench"]
_DEFAULT_LIMIT = 200


# ---------------------------------------------------------------------------
# Core split builder
# ---------------------------------------------------------------------------


def build_split(name: str, sources: dict[str, int | None]) -> Split:
    """Load each source via loaders.load and concatenate into one Split.

    Args:
        name: name for the resulting Split (e.g. "poc_raw").
        sources: maps source-name -> per-source limit (None = all).

    Returns:
        Split with all successfully-loaded Problems concatenated.

    Warnings for failed sources are printed to stderr so one bad source
    (e.g. gated GPQA without HF_TOKEN) does not abort the whole build.
    """
    problems: list[Problem] = []
    for source, limit in sources.items():
        try:
            batch = loaders.load(source, limit=limit)
            problems.extend(batch)
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: skipping source '{source}': {exc}", file=sys.stderr)
    return Split(name=name, problems=problems)


# ---------------------------------------------------------------------------
# JSONL persistence
# ---------------------------------------------------------------------------


def save_split(split: Split, path: Path) -> None:
    """Write split to a JSONL file (one Problem JSON object per line).

    Parent directories are created as needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for problem in split.problems:
            fh.write(json.dumps(problem.model_dump()) + "\n")


def load_split(path: Path) -> Split:
    """Read a JSONL file written by save_split back into a Split.

    The Split name is taken from the file stem (e.g. "poc_raw").
    """
    problems: list[Problem] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                problems.append(Problem(**json.loads(line)))
    return Split(name=path.stem, problems=problems)


# ---------------------------------------------------------------------------
# Count report
# ---------------------------------------------------------------------------


def report(split: Split) -> str:
    """Return a readable plain-text report: totals, domain, source, verify_type."""
    lines: list[str] = []
    total = len(split)

    lines.append(f"Split : {split.name}")
    lines.append(f"Total : {total}")
    lines.append("")

    # --- by domain ---
    by_domain = split.by_domain()
    lines.append("By domain")
    lines.append("-" * 30)
    for domain, count in sorted(by_domain.items()):
        pct = count / total * 100 if total else 0.0
        lines.append(f"  {domain:<18} {count:>6}  ({pct:5.1f}%)")
    lines.append("")

    # --- by source ---
    by_source: dict[str, int] = {}
    for p in split.problems:
        by_source[p.source] = by_source.get(p.source, 0) + 1
    lines.append("By source")
    lines.append("-" * 30)
    for source, count in sorted(by_source.items()):
        pct = count / total * 100 if total else 0.0
        lines.append(f"  {source:<18} {count:>6}  ({pct:5.1f}%)")
    lines.append("")

    # --- by verify_type ---
    by_vtype: dict[str, int] = {}
    for p in split.problems:
        by_vtype[p.verify_type.value] = by_vtype.get(p.verify_type.value, 0) + 1
    lines.append("By verify_type")
    lines.append("-" * 30)
    for vtype, count in sorted(by_vtype.items()):
        pct = count / total * 100 if total else 0.0
        lines.append(f"  {vtype:<18} {count:>6}  ({pct:5.1f}%)")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point: build, save, and report a split."""
    parser = argparse.ArgumentParser(
        prog="python -m open_fugu.data.build",
        description="Build a normalized JSONL dataset split from benchmark loaders.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=_DATA_DIR / "poc_raw.jsonl",
        help="Output JSONL path (default: <repo_root>/data/poc_raw.jsonl)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=_DEFAULT_LIMIT,
        help="Per-source problem cap (default: 200). Use 0 for unlimited.",
    )
    parser.add_argument(
        "--sources",
        type=str,
        default=",".join(_DEFAULT_SOURCES),
        help="Comma-separated source names (default: math500,mmlu,livecodebench)",
    )
    args = parser.parse_args()

    limit: int | None = args.limit if args.limit > 0 else None
    source_names = [s.strip() for s in args.sources.split(",") if s.strip()]
    sources: dict[str, int | None] = {s: limit for s in source_names}

    out: Path = args.out

    print(f"Building split from sources: {source_names}  limit={limit}", file=sys.stderr)
    split = build_split(name=out.stem, sources=sources)

    save_split(split, out)
    print(f"Saved {len(split)} problems -> {out}", file=sys.stderr)

    # Round-trip verify
    loaded = load_split(out)
    if len(loaded) != len(split):
        print(
            f"ERROR: round-trip mismatch — saved {len(split)}, reloaded {len(loaded)}",
            file=sys.stderr,
        )
        sys.exit(1)

    print(report(split))


if __name__ == "__main__":
    main()
