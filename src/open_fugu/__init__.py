"""open-fugu — learned multi-agent LLM coordination (TRINITY + Conductor) on LangGraph."""

from open_fugu.config import get_settings
from open_fugu.pool import POOL, POOL_BY_ID, Tier, WorkerSpec, call_cost_usd

__version__ = "0.1.0"
__all__ = [
    "get_settings",
    "POOL",
    "POOL_BY_ID",
    "Tier",
    "WorkerSpec",
    "call_cost_usd",
    "__version__",
]
