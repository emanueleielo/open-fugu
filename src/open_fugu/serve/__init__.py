"""OpenAI-compatible serve endpoint — `run_trinity`/`run_conductor` behind one URL."""
from __future__ import annotations

from open_fugu.serve.app import chat_completion, create_server, list_models, main

__all__ = ["chat_completion", "list_models", "create_server", "main"]
