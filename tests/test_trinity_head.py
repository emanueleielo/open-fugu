"""Tests for trinity_head.py — fast torch-only tests that do NOT load Qwen3-0.6B.

The heavy real-model tests are gated behind FUGU_HEAVY_TESTS so the default
suite stays fast and torch-free in terms of model loading.
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import torch.nn as nn

from open_fugu.scaffold.trinity_head import SVFLinear, ROUTER_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Fast torch-only tests (no model loading)
# ---------------------------------------------------------------------------


def _make_svf(out_features: int = 48, in_features: int = 64, seed: int = 0) -> tuple[nn.Linear, SVFLinear]:
    """Build a random Linear and wrap it in SVFLinear."""
    torch.manual_seed(seed)
    linear = nn.Linear(in_features, out_features)
    svf = SVFLinear(linear)
    return linear, svf


class TestSVFLinear:
    def test_delta_init_is_zeros(self):
        """A freshly constructed SVFLinear must have delta == 0 everywhere."""
        _, svf = _make_svf()
        assert torch.all(svf.delta == 0).item(), "delta must be all-zeros at init"

    def test_energy_preservation_identity_at_delta_zero(self):
        """At delta=0: effective_weight() == original weight (energy-preserving renorm = 1)."""
        linear, svf = _make_svf(out_features=48, in_features=64)
        w_eff = svf.effective_weight()
        # SVD reconstruction in fp32 introduces tiny numerical noise → atol 1e-4
        assert torch.allclose(w_eff, linear.weight.float(), atol=1e-4), (
            f"Max abs diff: {(w_eff - linear.weight.float()).abs().max().item():.2e}"
        )

    def test_forward_matches_linear_at_delta_zero(self):
        """SVFLinear(x) ≈ linear(x) when delta=0 (within fp32 SVD noise)."""
        linear, svf = _make_svf(out_features=48, in_features=64)
        torch.manual_seed(42)
        x = torch.randn(8, 64)
        out_linear = linear(x)
        out_svf = svf(x)
        assert torch.allclose(out_svf, out_linear, atol=1e-4), (
            f"Max abs diff: {(out_svf - out_linear).abs().max().item():.2e}"
        )

    def test_nonzero_delta_changes_weight(self):
        """Non-uniform delta must change the effective weight.

        Note: a uniform delta (all values equal) is cancelled by the energy-
        preserving renorm — that is correct math, not a bug.  We must use a
        *non-uniform* delta to produce a real change.
        """
        _, svf = _make_svf()
        w_orig = svf.effective_weight().detach().clone()
        with torch.no_grad():
            # non-uniform: first half positive, second half zero → renorm ≠ 1
            half = svf.delta.numel() // 2
            svf.delta[:half] = 0.2
            svf.delta[half:] = 0.0
        w_new = svf.effective_weight()
        assert not torch.allclose(w_orig, w_new, atol=1e-6), (
            "effective_weight unchanged after setting non-uniform delta"
        )

    def test_energy_preserved_at_nonzero_delta(self):
        """Sum of singular values of effective weight ≈ sum of original singular values."""
        _, svf = _make_svf(out_features=48, in_features=64, seed=7)
        with torch.no_grad():
            svf.delta.uniform_(-0.3, 0.3)  # random nonzero delta

        w_eff = svf.effective_weight()
        # singular values of effective weight
        _, s_eff, _ = torch.linalg.svd(w_eff, full_matrices=False)
        s_orig_sum = svf.s.sum()
        s_eff_sum = s_eff.sum()
        assert torch.allclose(s_eff_sum, s_orig_sum, rtol=1e-4), (
            f"Energy not preserved: orig sum={s_orig_sum:.4f}, eff sum={s_eff_sum:.4f}"
        )

    def test_bias_buffer_preserved(self):
        """SVFLinear must preserve the original bias as a buffer (not a parameter)."""
        torch.manual_seed(0)
        linear = nn.Linear(16, 8)  # has bias by default
        svf = SVFLinear(linear)
        assert svf.bias is not None
        assert torch.allclose(svf.bias, linear.bias.float())
        # bias must be a buffer, not a parameter
        assert "bias" not in dict(svf.named_parameters())
        assert "bias" in dict(svf.named_buffers())

    def test_no_bias_linear(self):
        """SVFLinear wrapping a bias-free Linear must have bias=None."""
        torch.manual_seed(0)
        linear = nn.Linear(16, 8, bias=False)
        svf = SVFLinear(linear)
        assert svf.bias is None


class TestRouterSystemPrompt:
    def test_prompt_contains_placeholder(self):
        """ROUTER_SYSTEM_PROMPT must contain the {num_agents} placeholder."""
        assert "{num_agents}" in ROUTER_SYSTEM_PROMPT

    def test_prompt_formats_correctly(self):
        """Formatting ROUTER_SYSTEM_PROMPT with num_agents=4 must not raise."""
        result = ROUTER_SYSTEM_PROMPT.format(num_agents=4)
        assert "4" in result
        assert "{num_agents}" not in result


# ---------------------------------------------------------------------------
# Heavy tests — gated behind FUGU_HEAVY_TESTS; skipped by default
# ---------------------------------------------------------------------------

_HEAVY = pytest.mark.skipif(
    not os.getenv("FUGU_HEAVY_TESTS"),
    reason="Set FUGU_HEAVY_TESTS=1 to run real-model tests (loads Qwen3-0.6B, ~slow)",
)


@_HEAVY
def test_coordinator_forward_shape_and_uniform_at_zero():
    """With all-zero params (head.weight=0, delta=0), logits should be uniform."""
    from open_fugu.scaffold.trinity_head import TrinityCoordinator
    from open_fugu.pool import POOL

    coord = TrinityCoordinator(device="cpu")
    n = coord.n_models

    # num_params: 7 SVF delta-vectors × 1024 + bias-free head (n+3) × 1024
    hidden = coord.base.config.hidden_size  # 1024
    expected_params = 7 * hidden + (n + 3) * hidden
    assert coord.num_params == expected_params, (
        f"num_params={coord.num_params}, expected {expected_params}"
    )

    model_logits, role_logits = coord.forward_logits("2+2?")
    assert model_logits.shape == (n,), f"model_logits shape: {model_logits.shape}"
    assert role_logits.shape == (3,), f"role_logits shape: {role_logits.shape}"

    # With zero head weight: W @ h = 0 for any h → all logits equal
    assert torch.allclose(model_logits, model_logits[0].expand_as(model_logits), atol=1e-6), (
        "Expected uniform model logits with zero-init head"
    )
    assert torch.allclose(role_logits, role_logits[0].expand_as(role_logits), atol=1e-6), (
        "Expected uniform role logits with zero-init head"
    )


@_HEAVY
def test_coordinator_param_roundtrip():
    """get_params → set_params round-trip: params unchanged; random load works."""
    from open_fugu.scaffold.trinity_head import TrinityCoordinator

    coord = TrinityCoordinator(device="cpu")
    params_before = coord.get_params()

    # Round-trip with zero vector
    coord.set_params(params_before)
    params_after = coord.get_params()
    np.testing.assert_allclose(params_before, params_after, rtol=1e-6)

    # Load a random vector and confirm logits change
    rng = np.random.default_rng(42)
    random_vec = rng.standard_normal(coord.num_params) * 0.01
    coord.set_params(random_vec)
    model_logits, role_logits = coord.forward_logits("2+2?")
    # With nonzero head, logits must not all be equal
    assert not torch.allclose(model_logits, model_logits[0].expand_as(model_logits), atol=1e-8), (
        "Expected non-uniform model logits after loading random params"
    )


@_HEAVY
def test_coordinator_num_params_exact():
    """num_params must be exactly 7*1024 + (n_models+3)*1024 for default pool."""
    from open_fugu.scaffold.trinity_head import TrinityCoordinator

    coord = TrinityCoordinator(device="cpu")
    hidden = coord.base.config.hidden_size  # 1024
    expected = 7 * hidden + (coord.n_models + 3) * hidden
    assert coord.num_params == expected, (
        f"num_params={coord.num_params}, expected {expected} "
        f"(7*{hidden} SVF + ({coord.n_models}+3)*{hidden} head)"
    )
