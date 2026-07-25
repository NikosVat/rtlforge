"""Contamination check: 8-gram overlap of fresh problems vs the vendored public set.

If a hand-authored held-out problem shares long token runs with any public
problem, it isn't really held out. We tokenize prompt+reference, take the set of
8-grams, and measure what fraction of a held-out problem's 8-grams also appear
anywhere in the public set. Rewrite tripping problems — do NOT relax the gate.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

N = 8


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(text: str, n: int = N) -> set[tuple[str, ...]]:
    toks = _tokens(text)
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def _problem_text(problem: dict) -> str:
    return f"{problem['prompt']}\n{problem['reference']}"


def _overlap_one(problem: dict, public_grams: set[tuple[str, ...]]) -> float:
    grams = _ngrams(_problem_text(problem))
    if not grams:
        return 0.0
    return len(grams & public_grams) / len(grams)


def max_overlap(held_out: Sequence[dict] | dict, public: Sequence[dict]) -> float:
    """Max 8-gram overlap ratio of held_out problem(s) against the ENTIRE public set.

    `held_out` may be one problem dict or a list of them; `public` is the list of
    public problems. Returns the largest per-problem overlap ratio (0..1).
    """
    if isinstance(held_out, dict):
        held_out = [held_out]
    public_grams: set[tuple[str, ...]] = set()
    for p in public:
        public_grams |= _ngrams(_problem_text(p))
    if not held_out:
        return 0.0
    return max(_overlap_one(p, public_grams) for p in held_out)
