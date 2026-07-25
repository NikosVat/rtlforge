"""Held-out set must be genuinely fresh: low 8-gram overlap vs the public set.

No EDA tools needed — pure text. If a fresh problem trips the threshold, rewrite
that problem; do NOT lower the threshold.
"""
import json
from pathlib import Path

from eval.contamination import max_overlap

TASKS = Path(__file__).resolve().parents[2] / "eval" / "tasks"


def _load(name):
    path = TASKS / name
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_held_out_is_fresh():
    public = _load("public.jsonl")
    held_out = _load("held_out.jsonl")
    assert len(held_out) >= 10, "need at least 10 held-out problems"
    overlap = max_overlap(held_out, public)
    assert overlap < 0.15, f"held-out contamination too high: {overlap:.3f}"
