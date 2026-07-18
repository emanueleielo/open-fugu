"""Code-execution sandbox for verifying model-generated solutions.

The generated code is UNTRUSTED. We run each candidate in a fresh *process*
(never a thread) with a wall-clock timeout, an isolated temp working dir, and
best-effort POSIX resource limits (CPU + address space) applied in a child
``preexec_fn``. The whole process group is killed on timeout so nothing leaks.

Two backends sit behind one interface:

* **portable** (default) — pure ``subprocess``; runs and is testable on macOS.
* **nsjail** (optional) — if the ``nsjail`` binary is present (our Linux/RunPod
  training box) the same argv is wrapped for namespace/seccomp isolation. We
  fall back to portable transparently when it is absent.

CAVEATS (documented because they bite on this dev machine):
  * macOS has no namespaces/seccomp, so the portable backend gives *resource*
    limits but NOT true network/filesystem isolation. Real isolation needs the
    nsjail backend on Linux. We still set ``-I`` (isolated) python and an empty
    network-ish env, but treat macOS as best-effort only.
  * ``RLIMIT_AS`` is unreliable on darwin (the Python interpreter itself can
    fail to start under a tight address-space cap). We therefore skip the
    memory rlimit on darwin and rely on the wall-clock + CPU limit instead.
"""
from __future__ import annotations

import ast
import json
import os
import re
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass

from open_fugu.data.schema import Problem

# Worker LLMs almost always wrap a solution in a ```python … ``` markdown fence;
# the sandbox needs the bare program or it dies with SyntaxError. This pulls the
# code back out (see `extract_code`). The info-string after the opening fence
# (``python``, ``py``, ``python3``, even none) is matched generically so we are
# robust to whatever tag — or no tag — the worker emits.
_CODE_FENCE = re.compile(r"```[^\n`]*\r?\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    """Return the bare program from a worker answer.

    Covers every shape a worker uses:
      * ```python … ``` / ```py … ``` / ```python3 … ``` / ``` … ``` (any tag) ->
        return the longest fenced block (the solution, not an inline snippet);
      * no fence at all (bare code) -> return the text stripped (no-op).
    """
    blocks = _CODE_FENCE.findall(text)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()

# Resolved once at import time; cheap and avoids per-call lookups.
_IS_POSIX = os.name == "posix"
_IS_DARWIN = sys.platform == "darwin"
_NSJAIL = shutil.which("nsjail")  # None on macOS / when not installed.


@dataclass
class ExecResult:
    """Outcome of a single code run."""

    ok: bool          # process exited 0 and did not time out
    stdout: str
    stderr: str
    timed_out: bool


def _limits(mem_mb: int, cpu_seconds: int = 30):
    """Build a ``preexec_fn`` that isolates the child into its own process group
    and applies best-effort CPU / memory rlimits. Returns None off POSIX."""
    if not _IS_POSIX:
        return None

    def apply() -> None:
        # New session/group so we can kill the whole subtree on timeout.
        os.setsid()
        # CPU time is a hard backstop in case wall-clock is gamed by sleeping
        # in C; keep it generous relative to typical wall timeouts.
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        except (ValueError, OSError):
            pass
        # Address space cap — skipped on darwin where it breaks interpreter
        # startup; reliable on Linux.
        if not _IS_DARWIN:
            try:
                soft = mem_mb * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (soft, soft))
            except (ValueError, OSError):
                pass

    return apply


def _kill_group(proc: subprocess.Popen) -> None:
    """Best-effort kill of the child's whole process group."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def _argv(script_path: str) -> list[str]:
    """Python invocation for a candidate script, hardened where we can.

    ``-I`` runs in isolated mode (ignores env like PYTHON* and the user site
    dir). On Linux with nsjail available we additionally wrap the command for
    namespace/seccomp isolation.
    """
    base = [sys.executable, "-I", script_path]
    if _NSJAIL:
        # Minimal nsjail wrap: time limit is enforced by us; nsjail adds the
        # real namespace/seccomp/network isolation we cannot get on macOS.
        return [
            _NSJAIL, "--quiet", "--disable_proc",
            "--rlimit_as", "max", "--", *base,
        ]
    return base


def run_code(
    code: str,
    stdin: str = "",
    timeout: float = 10.0,
    mem_mb: int = 512,
) -> ExecResult:
    """Run ``code`` as a standalone Python program in an isolated subprocess.

    Feeds ``stdin`` to the process, captures stdout/stderr, enforces a wall-clock
    ``timeout`` (killing the whole process group), and applies best-effort POSIX
    resource limits. This is the core primitive every test runner builds on.
    """
    workdir = tempfile.mkdtemp(prefix="fugu_sbx_")
    script_path = os.path.join(workdir, "candidate.py")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(code)

    # Stripped env: drop anything that could redirect imports / leak secrets.
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}

    proc = subprocess.Popen(
        _argv(script_path),
        cwd=workdir,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        # CPU backstop a little above the wall-clock budget.
        preexec_fn=_limits(mem_mb, cpu_seconds=int(timeout) + 5),
        start_new_session=not _IS_POSIX,  # POSIX uses setsid() in preexec_fn
    )
    try:
        out, err = proc.communicate(input=stdin, timeout=timeout)
        return ExecResult(ok=proc.returncode == 0, stdout=out, stderr=err, timed_out=False)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        out, err = proc.communicate()  # drain pipes so no zombie / FD leak
        return ExecResult(ok=False, stdout=out or "", stderr=err or "", timed_out=True)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _norm(text: str) -> str:
    """Normalize program output for comparison: strip trailing whitespace on
    each line and drop trailing blank lines."""
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def run_stdin_tests(code: str, tests: list[dict], timeout: float = 10.0) -> float:
    """LiveCodeBench stdin tests: run ``code`` once per case feeding ``input``,
    compare normalized stdout to ``output``. Returns fraction passed in [0, 1].
    """
    if not tests:
        return 0.0
    passed = 0
    for t in tests:
        res = run_code(code, stdin=t.get("input", ""), timeout=timeout)
        if res.ok and not res.timed_out and _norm(res.stdout) == _norm(t.get("output", "")):
            passed += 1
    return passed / len(tests)


# Harness for LiveCodeBench "functional" cases. The candidate defines a function
# (named per starter_code / the problem's entry point). LCB serializes each call
# as input=<args>, output=<expected return>. We wrap the candidate, parse the
# input lines as positional args via ast.literal_eval, call the entry function,
# and json-compare the return to the expected output.
#
# Limits (documented): we cover the common case where `input` is one literal per
# line (the LCB convention) and the entry point is the single top-level def, or
# named in metadata. Problems using class-based `Solution` methods or custom
# arg framing fall outside this and will score 0 for those cases.
_FUNC_HARNESS = textwrap.dedent(
    """
    import ast, json, sys
    _fugu_marker = sys.stdin.readline().strip()

    {candidate}

    def _entry():
        names = [n for n, v in list(globals().items())
                 if callable(v) and getattr(v, "__module__", None) == "__main__"
                 and not n.startswith("_")]
        wanted = {entry!r}
        if wanted and wanted in globals():
            return globals()[wanted]
        # Prefer a Solution class method if present (LCB functional style).
        if "Solution" in globals():
            sol = globals()["Solution"]()
            meths = [m for m in dir(sol) if not m.startswith("_") and callable(getattr(sol, m))]
            if len(meths) == 1:
                return getattr(sol, meths[0])
        return globals()[names[-1]] if names else None

    fn = _entry()
    raw = sys.stdin.read()
    args = [ast.literal_eval(ln) for ln in raw.splitlines() if ln.strip() != ""]
    result = fn(*args)
    print()
    print(_fugu_marker, json.dumps(result))
    """
).strip()


def run_functional_tests(code: str, tests: list[dict], timeout: float = 10.0) -> float:
    """LiveCodeBench functional tests: call the entry function with parsed args
    and compare its return to the expected output. Returns fraction passed.

    See ``_FUNC_HARNESS`` for the supported call convention and its limits.
    """
    if not tests:
        return 0.0
    entry = ""  # filled per-call from the test dict if present
    passed = 0
    for t in tests:
        harness = _FUNC_HARNESS.format(
            candidate=code, entry=t.get("entry_point") or entry
        )
        # The return value is printed on a line tagged with a per-run marker so
        # the candidate's own prints (debug output, at import or inside the
        # call) do not corrupt the comparison.
        marker = "FUGU_RESULT_" + secrets.token_hex(16)
        res = run_code(harness, stdin=f"{marker}\n{t.get('input', '')}", timeout=timeout)
        if not (res.ok and not res.timed_out):
            continue
        got = _tagged_output(res.stdout, marker)
        if got is not None and _functional_equal(got, t.get("output", "")):
            passed += 1
    return passed / len(tests)


def _tagged_output(stdout: str, marker: str) -> str | None:
    """The payload of the last ``<marker> <payload>`` line, or None if absent."""
    prefix = marker + " "
    for line in reversed(stdout.splitlines()):
        if line.startswith(prefix):
            return line[len(prefix):]
    return None


def _functional_equal(got_stdout: str, expected: str) -> bool:
    """Compare a json-dumped return value against the expected output, falling
    back to literal/string comparison when the expected side is not JSON."""
    got_text = _norm(got_stdout)
    try:
        got = json.loads(got_text)
    except (json.JSONDecodeError, ValueError):
        return got_text == _norm(expected)
    # Try to coerce expected into a comparable value.
    for parse in (json.loads, ast.literal_eval):
        try:
            return got == parse(expected.strip())
        except (ValueError, SyntaxError, TypeError):
            continue
    return got_text == _norm(expected)


def run_bigcodebench(code: str, harness: str, entry_point: str | None, timeout: float = 30.0) -> float:
    """Run a BigCodeBench unittest harness against the candidate solution.

    BCB harnesses reference the solution's functions/classes by bare name, so we
    concatenate ``code`` then ``harness`` into one module and run unittest on it.
    Returns 1.0 if every test passes, else the fraction of passing tests (0.0 on
    import/collection error). ``entry_point`` is accepted for API symmetry; the
    bare-name convention means we don't need to alias it.

    The score line carries a per-run random nonce that is fed on stdin (never
    written into the script), so a candidate cannot forge a passing score by
    simply printing a ``FUGU_SCORE`` line and exiting before the tests run. This
    raises the bar against reward hacking; it is not a boundary against code
    that deliberately introspects the harness (see SECURITY.md).
    """
    nonce = secrets.token_hex(16)
    runner = textwrap.dedent(
        """
        import sys as _fugu_sys
        _fugu_nonce = _fugu_sys.stdin.readline().strip()

        {code}

        {harness}

        if __name__ == "__main__":
            import sys, unittest
            suite = unittest.TestLoader().loadTestsFromModule(sys.modules["__main__"])
            res = unittest.TextTestRunner(verbosity=0).run(suite)
            total = res.testsRun
            failed = len(res.failures) + len(res.errors)
            # Emit a parseable score line for the parent to read.
            print("FUGU_SCORE", _fugu_nonce, total, failed)
            sys.exit(0)
        """
    ).strip().format(code=code, harness=harness)

    res = run_code(runner, stdin=nonce + "\n", timeout=timeout)
    for line in reversed(res.stdout.splitlines()):
        parts = line.split()
        if len(parts) == 4 and parts[0] == "FUGU_SCORE" and parts[1] == nonce:
            try:
                total, failed = int(parts[2]), int(parts[3])
            except ValueError:
                continue
            if total <= 0:
                return 0.0
            return max(0.0, (total - failed) / total)
    return 0.0  # harness failed to run / collect (e.g. solution import error)


def run_code_tests(problem: Problem, code: str, timeout: float = 10.0) -> float:
    """Dispatch on test shape and return the fraction of tests passed in [0, 1].

    Routes:
      * ``{"harness": ...}``                      -> BigCodeBench unittest harness
      * ``{"testtype": "functional", ...}``       -> LiveCodeBench functional
      * ``{"input"/"output", ...}`` (else stdin)  -> LiveCodeBench stdin
    Unknown shapes return 0.0 (commented below).
    """
    tests = problem.tests or []
    if not tests:
        return 0.0

    # Worker answers arrive as prose wrapping a fenced code block; unwrap it to
    # the bare program before any backend runs it.
    code = extract_code(code)

    first = tests[0]
    if "harness" in first:
        # BigCodeBench: one harness string (loaders store a single-element list).
        return run_bigcodebench(
            code, first["harness"], problem.metadata.get("entry_point"),
            timeout=max(timeout, 30.0),
        )

    if first.get("testtype") == "functional":
        return run_functional_tests(code, tests, timeout=timeout)

    if "input" in first or "output" in first:
        # Default LiveCodeBench path (testtype "stdin" or unspecified).
        return run_stdin_tests(code, tests, timeout=timeout)

    # Unknown shape: no safe way to verify -> treat as failed.
    return 0.0
