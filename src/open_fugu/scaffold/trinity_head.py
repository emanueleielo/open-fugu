"""TRINITY coordinator: a tiny SLM that routes a task to one model + one role.

The coordinator is the post-trained ``Qwen/Qwen3-0.6B`` base model, kept frozen,
with two small trainable surfaces:

* a **linear head** mapping the penultimate-token hidden state (1024-d) to
  ``n_models + 3`` logits (model choice + role: thinker/worker/verifier).
  The head is bias-free (matching the reference checkpoint) and zero-initialized
  so the flat param vector starts at x0=0 (required for CMA-ES warm-start).
* **SVF (Singular Value Fine-tuning)** on the 2nd-to-last decoder layer — for
  each linear weight ``W = U·diag(s)·Vᵀ`` we learn only a per-singular-value
  offset ``delta`` (init zeros). The effective weight uses energy-preserving
  renorm: ``W' = (U·diag(s*(1+delta))·Vᵀ) * (sum(s)/sum(s*(1+delta)))``.
  At delta=0: scale=1, renorm=1 → W'==W exactly (identity init).

Only (SVF delta-vectors + head weight) are trainable (~14K params for the
default 4-model pool); the base stays frozen.  ``get_params``/``set_params``
expose all trainable params as one flat vector so Phase 7's CMA-ES can optimize
them.

Input convention: the router conditions on a **raw** "role: content" transcript
(NOT a chat template) — verified decisive in the reference (95% vs 11% role
accuracy). The router's own system prompt is prepended as a system message.
Hidden state is read at position **-2** (penultimate token), not -1.
"""
from __future__ import annotations

import os
import threading

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from open_fugu.device import get_device
from open_fugu.pool import POOL

ROLES: tuple[str, str, str] = ("thinker", "worker", "verifier")

# Router system prompt verbatim from the reference implementation (mini.py /
# core.py). Conditioning on this prompt is what makes raw "role: content"
# transcripts give 95% routing accuracy vs 11% with a chat template. [CODE/EXEC]
ROUTER_SYSTEM_PROMPT = (
    "You are a message dispatcher whose job is to coordinate {num_agents} agents "
    "to solve a problem. You check the problem and the discussion history and then "
    "decide which agent should respond next. Your first generated token's hidden "
    "state will be used as signal for decision making."
)

# Cap concurrent coordinator GPU forwards. The eval runs `decide()` from many
# worker threads at once (16-way); each forward's transient activations are small
# but unbounded concurrency lets peak VRAM creep until CUDA OOM on a 24 GB card.
# A bounded semaphore caps the simultaneous forwards (hence peak VRAM) without
# changing any result — it only serializes GPU access. The coordinator forward is
# fast (~0.1 s), so a small cap is not a throughput bottleneck for the API-bound run.
_GPU_FWD_SEM = threading.BoundedSemaphore(int(os.getenv("FUGU_GPU_FWD_CONCURRENCY", "4")))


class SVFLinear(nn.Module):
    """A frozen Linear reparameterized for Singular Value Fine-tuning.

    Stores the SVD ``(U, s, Vᵀ)`` of the original weight as buffers (no grad)
    and a trainable offset vector ``delta`` (init zeros). The effective weight
    uses energy-preserving renorm:

        scale   = 1 + delta               # delta=0 → scale=1
        s_scaled = s * scale
        W_eff   = (U * s_scaled) @ Vᵀ * (s.sum() / s_scaled.sum())

    At delta=0: s_scaled==s, renorm=1, W_eff==original weight exactly (identity
    init). Only ``delta`` is learned; U, s, Vᵀ are frozen buffers.
    """

    def __init__(self, linear: nn.Linear):
        super().__init__()
        weight = linear.weight.detach().float()  # (out, in)
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        self.register_buffer("u", u)        # (out, k)
        self.register_buffer("s", s)        # (k,)
        self.register_buffer("vh", vh)      # (k, in)
        self.delta = nn.Parameter(torch.zeros_like(s))  # (k,) — init zeros → identity
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().float())
        else:
            self.bias = None

    def effective_weight(self) -> torch.Tensor:
        scale = 1.0 + self.delta                        # (k,)
        s_scaled = self.s * scale                       # (k,)
        renorm = self.s.sum() / s_scaled.sum()          # energy-preserving scalar
        return (self.u * s_scaled) @ self.vh * renorm   # (out, in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.effective_weight().to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return torch.nn.functional.linear(x, w, bias)


# Linear submodules of a Qwen3 decoder layer that SVF is applied to.
#
# DELIBERATE DEVIATION from the verified 9-matrix reference (embed_tokens +
# layer[-2]{q,k,v,o,gate,up,down} + lm_head = 9×1024 = 9216 offsets):
#
# We apply SVF only to the **7 layer[-2] matrices** (7×1024 = 7168 offsets).
#
#   embed_tokens: storing the SVD factors for a (vocab≈151936 × 1024) embedding
#       requires ~2.5 GB of U/V buffers PER replica — intractable when the
#       coordinator is replicated for CMA-ES population evaluation.
#
#   lm_head: a no-op for routing. The coordinator reads the backbone's penultimate
#       hidden state and never invokes lm_head; in Qwen3-0.6B lm_head is also
#       weight-tied to embed_tokens, so it would be the same buffers.
#
# The 7 layer[-2] matrices are exactly the weights that shape the penultimate
# hidden state h[-2] that the head reads — they are the faithful, tractable subset.
# This is a documented deviation (see _internal/ plan notes), not an oversight.
_SVF_TARGETS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


class TrinityCoordinator(nn.Module):
    """SLM coordinator producing (model index, role) for a task transcript."""

    def __init__(
        self,
        n_models: int = len(POOL),
        base_id: str = "Qwen/Qwen3-0.6B",
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.n_models = n_models
        self.device_ = get_device() if device is None else torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(base_id)
        # float32: the SVF/head reconstructions are float32, and bf16 matmul is
        # buggy on MPS; a 0.6B model in fp32 is cheap and keeps dtypes consistent.
        # (No output_hidden_states here: forward_logits reads `last_hidden_state`
        # from the inner backbone and explicitly passes output_hidden_states=False
        # to keep VRAM flat — a config-level True would be dead/misleading.)
        self.base = AutoModelForCausalLM.from_pretrained(
            base_id, dtype=torch.float32
        )
        self.base.requires_grad_(False)
        self.base.eval()

        hidden = self.base.config.hidden_size
        # Bias-free head: the reference checkpoint has no bias (W_head @ h only).
        # Zero-initialized so x0=0 → uniform initial routing (all logits equal).
        self.head = nn.Linear(hidden, n_models + len(ROLES), bias=False)
        nn.init.zeros_(self.head.weight)

        self._install_svf()

        self.base.to(self.device_)
        self.head.to(self.device_)

    def _install_svf(self) -> None:
        """Replace the 2nd-to-last layer's target Linears with SVFLinear."""
        layer = self.base.model.layers[-2]
        self.svf_layers = nn.ModuleDict()
        for path in _SVF_TARGETS:
            parent_name, _, attr = path.rpartition(".")
            parent = layer.get_submodule(parent_name)
            svf = SVFLinear(getattr(parent, attr))
            setattr(parent, attr, svf)
            self.svf_layers[path.replace(".", "_")] = svf

    # --- forward / decision -------------------------------------------------

    @torch.no_grad()
    def forward_logits(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the SLM on ``text`` and return (model_logits, role_logits).

        Input is built as two messages [system=ROUTER_SYSTEM_PROMPT, user=text]
        rendered as raw "role: content" lines — NOT a chat template. This was
        proven decisive in the reference: 95% vs 11% role accuracy. [EXEC]

        Hidden state is read at position -2 (penultimate token). [CODE]

        Wrapped in ``no_grad``: CMA-ES is gradient-free (params are loaded via
        ``set_params``, never backprop), so autograd tracking here would only retain
        activation graphs on the GPU indefinitely — which leaked VRAM until a long run
        hit CUDA OOM and the breaker aborted it. Inference-only ⇒ disabling grad is both
        correct and necessary.
        """
        messages = [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT.format(num_agents=self.n_models)},
            {"role": "user", "content": text},
        ]
        prompt = "\n".join(f'{m["role"]}: {m["content"]}' for m in messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device_)
        # Run the INNER transformer (not the full CausalLM) and read last_hidden_state:
        #  - the CausalLM LM head would materialize a (1, seq_len, vocab≈151k) logits
        #    tensor (~1.2 GB/call on long prompts);
        #  - `use_cache=False` skips the past-key-values KV cache (useless for a single
        #    forward) whose GPU tensors otherwise linger per call and, under 16-way
        #    concurrency, creep VRAM to OOM;
        #  - `output_hidden_states=False` avoids retaining all 28 layers' states.
        # `last_hidden_state[0,-2]` is the penultimate-token post-norm state.
        # The semaphore bounds concurrent forwards so peak VRAM stays flat.
        with _GPU_FWD_SEM:
            out = self.base.model(**inputs, use_cache=False, output_hidden_states=False)
            h = out.last_hidden_state[0, -2, :]  # penultimate token, last layer [CODE]
            logits = self.head(h)
            return logits[: self.n_models], logits[self.n_models :]

    def decide(self, text: str) -> tuple[int, str]:
        """Argmax decision: (model_index, role_name)."""
        model_logits, role_logits = self.forward_logits(text)
        model_idx = int(model_logits.argmax().item())
        role = ROLES[int(role_logits.argmax().item())]
        return model_idx, role

    # --- flat param vector interface (for CMA-ES) ---------------------------

    def _trainable_params(self) -> list[nn.Parameter]:
        """Trainable params in a stable order: SVF delta-vectors, then head weight.

        Head is bias-free so head.bias is None — only head.weight is included.
        """
        params = [self.svf_layers[k.replace(".", "_")].delta for k in _SVF_TARGETS]
        params += [self.head.weight]
        return params

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self._trainable_params())

    def get_params(self) -> np.ndarray:
        """Flatten all trainable params into one 1-D float64 numpy array."""
        return np.concatenate(
            [p.detach().cpu().double().reshape(-1).numpy() for p in self._trainable_params()]
        )

    @torch.no_grad()
    def set_params(self, vec: np.ndarray) -> None:
        """Inverse of get_params: load a flat vector back into the params."""
        vec = np.asarray(vec, dtype=np.float64)
        offset = 0
        for p in self._trainable_params():
            n = p.numel()
            chunk = vec[offset : offset + n].reshape(p.shape)
            p.copy_(torch.from_numpy(chunk).to(p.device, p.dtype))
            offset += n
        if offset != vec.size:
            raise ValueError(f"vector size {vec.size} != num_params {offset}")
