"""Deterministic seeding (stdlib only, no numpy)."""

import os
import random


def set_seed(seed: int) -> None:
    """Seed Python's `random` and PYTHONHASHSEED for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
