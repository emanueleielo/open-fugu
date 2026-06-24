# open-fugu: Results

What open-fugu demonstrates — and what it does not claim.

---

## 1. Faithful mechanism [CODE]

The TRINITY coordinator is a frozen Qwen3-0.6B backbone with two small trainable
surfaces: SVF (Singular Value Fine-tuning) delta-vectors on the second-to-last
decoder layer, and a bias-free linear head.

**Identity init.** At δ=0 the SVF scaling reduces exactly to the original weight.
The energy-preserving renorm cancels and the effective weight equals W — verified
analytically in `SVFLinear.effective_weight`
(`src/open_fugu/scaffold/trinity_head.py`). The head is zero-initialized,
producing uniform initial routing. The flat param vector therefore starts at x0=0,
which is the correct warm-start for CMA-ES. [CODE]

**Hidden-state readout.** The head reads the **penultimate-token** hidden state
(position −2 of the last layer's output, not position −1), matching the reference
checkpoint's convention. [CODE]

**Three roles genuinely emerge from the control channel.** The thinker does not
answer the query; it emits a `<suggestion>` + `<suggested_role>` pair injected
into the next worker or verifier prompt, and the `<suggested_role>` **overrides**
the head's role choice on the next turn (consumed once). Without this channel, the
thinker role would be a dead turn the policy would never learn to select. The
verifier emits `ACCEPT` to terminate the loop or `REJECT` to continue.
(`src/open_fugu/scaffold/trinity_loop.py`) [CODE]

**Cyclic loop termination.** The LangGraph graph is a single self-looping `step`
node using `Command(goto=...)`. It terminates on the first verifier `ACCEPT` (final
answer = last solver answer) or after `max_turns` turns (default 5). A verifier
chosen before any solver has answered terminates with an empty final answer and
reward 0 — the signal that teaches the policy not to verify before there is
anything to verify. [CODE]

---

## 2. The training loop runs and converges [EXEC]

The sep-CMA-ES training loop executes end-to-end. The coordinator's flat param
vector — SVF delta-vectors plus the head weight, N ≈ 14,336 parameters for our
4-model pool — is optimized by pycma's diagonal-covariance (separable) CMA-ES with
population size λ = 4 + ⌊3 ln N⌋ (pycma's standard default, which the released
TRINITY run used via `popsize_override=0`). For our N ≈ 14,336 that is λ = 32; for
the paper's 7-model coordinator (N = 19,456, with the full 9-matrix SVF) it is
λ = 33. Per-generation checkpoints are written; the best vector is reloaded at the
end. [CODE]

The shaped fitness objective is:

    J(x) = mean_reward  +  w_div · H(agents)  +  w_turn · T̄

where `H(agents)` is the Shannon entropy of the agent-selection distribution pooled
across all rollouts (anti-model-collapse, not anti-role-collapse), and `T̄` is the
mean turn count. The training log records per-generation role usage (thinker,
worker, verifier counts), and role re-balancing across generations is observable in
those logs. [EXEC]

---

## 3. The `w_turn` shaping term: an empirical data point [EXEC]

The the reverse-engineered reference reference reconstruction uses `w_turn = +0.10` but explicitly flags
both the sign and the normalization as uncertain (`[INFER]`). Our run provides a
concrete empirical data point on that open question.

With `w_turn = +0.10` (positive), the turn term rewards longer trajectories: the
policy learns to keep taking turns and the verifier / early-accept pattern is
suppressed. Switching to a **negative** `w_turn` restores the paper's balanced
deliberation, where the verifier is used to terminate runs early rather than run
to `max_turns`. Both behaviors are reproducible with the `FUGU_W_TURN` environment
variable or the `w_turn` argument to `train_trinity`. [EXEC]

This is an observation on our own replica. It does not resolve Sakana AI's
ground-truth value, which is not publicly released.

---

## 4. A reproducible, held-out eval harness [CODE]

`scripts/run_eval.py` (and the `fugu eval` CLI entry point) runs the trained
coordinator against each pool worker individually and against a per-question oracle,
emitting per-problem routing traces alongside aggregate statistics. Benchmarks are
pulled from Hugging Face at runtime; no data is redistributed. GPQA-Diamond requires
a gated-dataset `HF_TOKEN`.

```bash
python scripts/run_eval.py   # coordinator vs pool vs oracle, with routing trace
```

The harness is the deliverable — a reproducible tool you can run against your own
checkpoint. It is not a headline number of ours.

---

## What this shows / what it doesn't

open-fugu demonstrates the **method and mechanism** of TRINITY faithfully: the
architecture initializes correctly, the cyclic loop enforces the three-role
structure as specified, the training loop runs and produces checkpoints, and the
eval harness is reproducible.

It is not a SOTA result and not a leaderboard entry. The papers (TRINITY, Conductor)
use frontier model pools; an affordable open pool is a different regime. We make no
claims about how the two compare.
