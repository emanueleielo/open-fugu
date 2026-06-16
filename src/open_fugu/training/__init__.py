"""Training loops: GRPO for Conductor, sep-CMA-ES for TRINITY."""
from __future__ import annotations

from open_fugu.training.trinity_cma import (
    load_checkpoint,
    run_cma,
    save_checkpoint,
    train_trinity,
)
from open_fugu.training.trinity_fitness import accuracy_of, make_fitness

# These are torch-free (the coordinator is taken duck-typed). Import a real
# TrinityCoordinator from open_fugu.scaffold.trinity_head when [train] is present.
__all__ = [
    "make_fitness",
    "accuracy_of",
    "run_cma",
    "train_trinity",
    "save_checkpoint",
    "load_checkpoint",
]
