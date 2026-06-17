"""TRINITY coordinator: a tiny SLM that routes a task to one model + one role.

The coordinator is the post-trained ``Qwen/Qwen3-0.6B`` base model, kept frozen,
with two small trainable surfaces:

* a **linear head** mapping the penultimate-token hidden state (1024-d) to
  ``n_models + 3`` logits (model choice + role: thinker/worker/verifier);
* **SVF (Singular Value Fine-tuning)** on the 2nd-to-last decoder layer — for
  each linear weight ``W = U·diag(s)·Vᵀ`` we learn only a per-singular-value
  scaling ``z`` (init ones), so the effective weight is ``U·diag(s⊙z)·Vᵀ``.

Only (SVF z-vectors + head) are trainable (~18K params); the base stays frozen.
``get_params``/``set_params`` expose all trainable params as one flat vector so
Phase 7's CMA-ES can optimize them.
"""
from __future__ import annotations

import os
import threading

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from open_fugu.device import get_device

ROLES: tuple[str, str, str] = ("thinker", "worker", "verifier")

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
    and a trainable scaling vector ``z`` (init ones). The forward uses the
    effective weight ``W' = U·diag(s⊙z)·Vᵀ``, so only ``z`` is learned.
    """

    def __init__(self, linear: nn.Linear):
        super().__init__()
        weight = linear.weight.detach().float()  # (out, in)
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        self.register_buffer("u", u)        # (out, k)
        self.register_buffer("s", s)        # (k,)
        self.register_buffer("vh", vh)      # (k, in)
        self.z = nn.Parameter(torch.ones_like(s))  # (k,)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().float())
        else:
            self.bias = None

    def effective_weight(self) -> torch.Tensor:
        return (self.u * (self.s * self.z)) @ self.vh  # (out, in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.effective_weight().to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return torch.nn.functional.linear(x, w, bias)


# Linear submodules of a Qwen3 decoder layer that SVF is applied to.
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
        n_models: int = 8,
        base_id: str = "Qwen/Qwen3-0.6B",
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.n_models = n_models
        self.device_ = get_device() if device is None else torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(base_id)
        # float32: the SVF/head reconstructions are float32, and bf16 matmul is
        # buggy on MPS; a 0.6B model in fp32 is cheap and keeps dtypes consistent.
        self.base = AutoModelForCausalLM.from_pretrained(
            base_id, output_hidden_states=True, dtype=torch.float32
        )
        self.base.requires_grad_(False)
        self.base.eval()

        hidden = self.base.config.hidden_size
        self.head = nn.Linear(hidden, n_models + len(ROLES))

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

        Wrapped in ``no_grad``: CMA-ES is gradient-free (params are loaded via
        ``set_params``, never backprop), so autograd tracking here would only retain
        activation graphs on the GPU indefinitely — which leaked VRAM until a long run
        hit CUDA OOM and the breaker aborted it. Inference-only ⇒ disabling grad is both
        correct and necessary.
        """
        messages = [{"role": "user", "content": text}]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device_)
        # Run the INNER transformer (not the full CausalLM) and read last_hidden_state:
        #  - the CausalLM LM head would materialize a (1, seq_len, vocab≈151k) logits
        #    tensor (~1.2 GB/call on long prompts);
        #  - `use_cache=False` skips the past-key-values KV cache (useless for a single
        #    forward) whose GPU tensors otherwise linger per call and, under 16-way
        #    concurrency, creep VRAM to OOM;
        #  - `output_hidden_states=False` avoids retaining all 28 layers' states.
        # `last_hidden_state[0,-1]` is the final-layer post-norm state, numerically
        # IDENTICAL to the full model's `hidden_states[-1]` (verified max abs diff 0.0),
        # so routing decisions are unchanged. The semaphore bounds concurrent forwards
        # so peak VRAM stays flat. All four are inference-only / fidelity-neutral.
        with _GPU_FWD_SEM:
            out = self.base.model(**inputs, use_cache=False, output_hidden_states=False)
            h = out.last_hidden_state[0, -1, :]  # last-token, last layer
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
        """Trainable params in a stable order: SVF z-vectors, then head."""
        params = [self.svf_layers[k.replace(".", "_")].z for k in _SVF_TARGETS]
        params += [self.head.weight, self.head.bias]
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
