"""Phase 0 smoke tests: package imports and the pool is well-formed."""

import open_fugu
from open_fugu import POOL, POOL_BY_ID, Tier, call_cost_usd, get_settings


def test_version():
    assert open_fugu.__version__ == "0.1.0"


def test_pool_shape():
    # 4-model pool selected by greedy marginal oracle (probe 2026-06-28), all OPEN via OpenRouter
    assert len(POOL) == 4
    assert all(w.tier == Tier.OPEN for w in POOL)
    assert all(w.direct_provider is None for w in POOL)
    assert len(POOL_BY_ID) == len(POOL)


def test_cost_helper():
    m = POOL_BY_ID["gpt-oss-20b"]
    # 1M in + 1M out at 0.03/0.14 = 0.17
    assert abs(call_cost_usd(m, 1_000_000, 1_000_000) - 0.17) < 1e-9


def test_settings_loads():
    s = get_settings()
    # OpenRouter key is configured in .env; this should be present.
    assert s.openrouter_base_url.startswith("https://")
