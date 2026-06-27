# Security Policy

## Reporting a vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, either:

- Email **security@open-fugu.dev** (placeholder — replace with a real address
  before publishing), or
- Open a [private security advisory](https://github.com/emanueleielo/open-fugu/security/advisories/new)
  on GitHub.

Include a clear description of the issue, steps to reproduce, and the version
or commit you tested against. We aim to respond within 5 business days.

---

## WARNING: `eval/sandbox.py` executes untrusted model-generated code

**This is the most important security property of this codebase to understand.**

`src/open_fugu/eval/sandbox.py` scores code benchmarks (LiveCodeBench,
BigCodeBench) by executing model-generated Python programs. That code is
**untrusted**: it was produced by an LLM and has not been reviewed by a human.

### What isolation the sandbox provides

- Each candidate program runs in a fresh child **process** (never a thread),
  with a wall-clock timeout and a CPU-time rlimit (`RLIMIT_CPU`) applied via a
  `preexec_fn`.
- The child's working directory is an isolated `tempfile.mkdtemp()` directory,
  cleaned up after each run.
- The environment passed to the child is stripped down to `PATH` and
  `PYTHONIOENCODING` — no credentials, no `HOME`, no `PYTHON*` variables.
- Python is invoked with `-I` (isolated mode), which ignores `PYTHONPATH`,
  `PYTHONSTARTUP`, and the user site directory.
- On timeout, the entire process group is killed with `SIGKILL`.

### What isolation the sandbox does NOT provide

- **On macOS (portable backend):** there are no Linux namespaces, no seccomp
  filter, and no network isolation. `RLIMIT_AS` (address-space cap) is
  intentionally skipped on darwin because it causes the Python interpreter
  itself to fail to start. A malicious program can make network connections,
  read arbitrary files accessible to the current user, and spawn subprocesses.
  The portable backend is **best-effort only**.

- **On Linux with `nsjail` present:** the sandbox additionally gains
  namespace/seccomp isolation, disabled `/proc`, and an address-space rlimit
  via nsjail. This is meaningfully stronger but still not a full VM/container
  boundary.

- In neither case does the sandbox prevent a malicious program from reading
  files the current user can read, exhausting disk space, or exfiltrating data
  over the network (on macOS / without network namespace isolation).

### Required precautions

> **Run `fugu eval` (and any direct use of `sandbox.py`) only in an isolated,
> sandboxed environment — a container, a VM, or a dedicated machine.**
>
> Never run it on a machine where the current user has access to secrets
> (API keys, SSH keys, credentials), sensitive data, or network services you
> care about protecting.
>
> The RunPod GPU box used for training already satisfies this: it is ephemeral,
> has no persistent secrets beyond the training session, and is discarded after
> use. Local developer machines do not satisfy this requirement.

The code-execution path is only reached during `fugu eval` (or a direct call to
`run_code_tests`). `fugu route`, `fugu conduct`, `fugu serve`, and `fugu --demo`
/ `fugu --self-test` do not execute model-generated code.
