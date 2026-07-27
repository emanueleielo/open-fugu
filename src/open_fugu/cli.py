"""The unified ``fugu`` command-line interface.

A single entry point over both coordinators and the project's tools:

* ``fugu route "<q>"``    — answer one problem via TRINITY (the cyclic 3-role loop)
* ``fugu conduct "<q>"``  — answer one problem via the Conductor (plan → execute)
* ``fugu serve``          — start the OpenAI-compatible endpoint
* ``fugu eval`` / ``fugu train`` — run the held-out eval / sep-CMA-ES training scripts
* ``fugu --self-test``    — offline smoke of both coordinators (zero keys; for CI)
* ``fugu --demo``         — offline demo of both coordinators on a toy problem

``--self-test`` and ``--demo`` are fully offline (mock seams), so they run with
**zero API keys and zero spend**. ``route``/``conduct`` accept ``--mock`` to do the
same on demand; otherwise they use the real coordinators (Conductor needs only an
API key; TRINITY needs the ``[train]`` extra + a checkpoint — see ``runtime.py``).
"""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

from open_fugu.config import REPO_ROOT
from open_fugu.runtime import COORDINATORS, run_coordinator
from open_fugu.serve.app import main as serve_main

_DEMO_PROBLEM = "A train travels 240 km at 80 km/h. How many hours does the trip take?"


def _print(msg: str = "") -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Subcommand handlers (each returns a process exit code)
# ---------------------------------------------------------------------------

def _cmd_route(question: str, coordinator: str, mock: bool) -> int:
    try:
        answer = run_coordinator(question, coordinator=coordinator, mock=mock)
    except (RuntimeError, ValueError) as exc:
        _print(f"error: {exc}")
        return 1
    _print(answer)
    return 0


def _find_script(name: str) -> Path | None:
    """Locate a research script (``scripts/<name>``) in the repo, if available."""
    for base in (REPO_ROOT, Path.cwd()):
        candidate = base / "scripts" / name
        if candidate.is_file():
            return candidate
    return None


def _cmd_run_script(name: str, label: str, forward: list[str]) -> int:
    """Delegate to a repo research script (eval/train) via runpy, forwarding argv."""
    script = _find_script(name)
    if script is None:
        _print(
            f"fugu {label} runs scripts/{name} from a source checkout, which was not "
            f"found (looked in {REPO_ROOT}/scripts and ./scripts).\n"
            f"Clone the repo and run from its root, or call `python scripts/{name}` directly."
        )
        return 1
    # The script reads its config from env knobs and runs its own main() on import
    # as __main__. Forward any extra args through sys.argv so its argparse (if any) sees them.
    saved_argv = sys.argv
    sys.argv = [str(script), *forward]
    try:
        runpy.run_path(str(script), run_name="__main__")
    except ModuleNotFoundError as exc:
        _print(
            f"error: fugu {label} needs the '{exc.name}' package, which is not installed. "
            "Install the training extra with `pip install -e '.[train]'`."
        )
        return 1
    finally:
        sys.argv = saved_argv
    return 0


def _cmd_serve(host: str, port: int) -> int:
    return serve_main(["--host", host, "--port", str(port)])


def _cmd_self_test() -> int:
    """Offline smoke: both coordinators must terminate with a non-empty answer."""
    ok = True
    for coord in ("trinity", "conductor"):
        answer = run_coordinator(_DEMO_PROBLEM, coordinator=coord, mock=True)
        passed = bool(answer and answer.strip())
        ok = ok and passed
        _print(f"  [{'PASS' if passed else 'FAIL'}] {coord:<9} -> {answer.strip()[:60]!r}")
    _print("self-test: " + ("PASS (offline, zero keys)" if ok else "FAIL"))
    return 0 if ok else 1


def _cmd_demo() -> int:
    """Offline demo: run both coordinators on a toy problem and show the answers."""
    _print(f"open-fugu demo (offline mock — zero keys, zero spend)\n\nProblem:\n  {_DEMO_PROBLEM}\n")
    for coord in ("trinity", "conductor"):
        answer = run_coordinator(_DEMO_PROBLEM, coordinator=coord, mock=True)
        _print(f"── {coord.upper()} ──\n{answer}\n")
    _print("(answers are clearly-labelled mocks; set up keys and drop --mock for real models)")
    return 0


# ---------------------------------------------------------------------------
# Argument parser + dispatch
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fugu",
        description="open-fugu — a LangGraph-native reimplementation of Sakana Fugu "
        "(TRINITY + Conductor).",
    )
    p.add_argument("--self-test", action="store_true",
                   help="offline smoke of both coordinators (zero keys); exits 0/1")
    p.add_argument("--demo", action="store_true",
                   help="offline demo of both coordinators on a toy problem")
    sub = p.add_subparsers(dest="command")

    pr = sub.add_parser("route", help="answer one problem via TRINITY")
    pr.add_argument("question")
    pr.add_argument("--coordinator", default="trinity", choices=COORDINATORS,
                    help="which coordinator to use (default: trinity)")
    pr.add_argument("--mock", action="store_true", help="use offline mock seams (zero keys)")

    pc = sub.add_parser("conduct", help="answer one problem via the Conductor")
    pc.add_argument("question")
    pc.add_argument("--mock", action="store_true", help="use offline mock seams (zero keys)")

    ps = sub.add_parser("serve", help="start the OpenAI-compatible endpoint")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8000)

    sub.add_parser("eval", help="run the held-out eval (scripts/run_eval.py)")
    sub.add_parser("train", help="run sep-CMA-ES training (scripts/run_trinity_poc.py)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args, extra = parser.parse_known_args(argv)

    # Top-level offline flags take precedence (handy as `fugu --self-test`).
    if args.self_test:
        return _cmd_self_test()
    if args.demo:
        return _cmd_demo()

    if args.command == "route":
        return _cmd_route(args.question, args.coordinator, args.mock)
    if args.command == "conduct":
        return _cmd_route(args.question, "conductor", args.mock)
    if args.command == "serve":
        return _cmd_serve(args.host, args.port)
    if args.command == "eval":
        return _cmd_run_script("run_eval.py", "eval", extra)
    if args.command == "train":
        return _cmd_run_script("run_trinity_poc.py", "train", extra)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
