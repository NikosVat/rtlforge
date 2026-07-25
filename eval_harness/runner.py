"""Minimal eval-harness skeleton: run a scorer over items and aggregate metrics."""

from collections.abc import Callable, Sequence
from math import comb
from typing import Any


def pass_at_k(results: Sequence[Any], k: int) -> float:
    """Mean unbiased pass@k over items.

    Each element of `results` is either a single outcome (bool/0-1) or a sequence
    of per-sample outcomes for that item. For an item with n samples and c correct,
    the unbiased estimator is 1 - C(n-c, k) / C(n, k). With one sample per item and
    k=1 this reduces to the plain pass rate.
    """
    if not results:
        return 0.0
    per_item = []
    for r in results:
        samples = list(r) if isinstance(r, (list, tuple)) else [r]
        n = len(samples)
        c = sum(1 for s in samples if s)
        kk = min(k, n)
        if n - c < kk:
            per_item.append(1.0)
        else:
            per_item.append(1.0 - comb(n - c, kk) / comb(n, kk))
    return sum(per_item) / len(per_item)


def run_eval(items: Sequence[Any], scorer: Callable[[Any], Any]) -> dict:
    """Score every item and return aggregate metrics."""
    results = [bool(scorer(item)) for item in items]
    n = len(results)
    passed = sum(results)
    return {
        "n": n,
        "num_passed": passed,
        "pass_rate": passed / n if n else 0.0,
        "pass_at_1": pass_at_k(results, 1),
    }
