"""R2c host gate for the authored spec->RTL training corpus (pure-read, no docker).

Proves eval/tasks/train.jsonl: exists at scale, covers the required categories,
carries the full split schema, renders through the same prompt builder R2b's
sampler uses, and is disjoint (id + 8-gram) from BOTH eval splits.
"""
from __future__ import annotations

from collections import Counter

from bake.prompts import build_prompt
from sft.train_pool import (
    HELDOUT_PATH,
    PUBLIC_PATH,
    _load,
    guard_disjoint,
    resolve_train_pool,
)

SCHEMA = ("dut_top", "id", "category", "prompt", "reference", "testbench")


def test_pool_size():
    assert len(resolve_train_pool()) >= 80


def test_category_coverage():
    counts = Counter(t["category"] for t in resolve_train_pool())
    assert len(counts) >= 8, f"need >= 8 categories, got {sorted(counts)}"
    thin = {c: n for c, n in counts.items() if n < 6}
    assert not thin, f"categories under 6 tasks: {thin}"


def test_schema_fields_present_and_nonempty():
    for t in resolve_train_pool():
        for field in SCHEMA:
            assert field in t and str(t[field]).strip(), f"{t.get('id')}: empty {field}"


def test_every_task_renders():
    # build_prompt is the render R2b's sampler asserts parity against; must not raise.
    for t in resolve_train_pool():
        msgs = build_prompt(t)
        assert msgs and msgs[-1]["content"], t["id"]


def test_ids_unique():
    ids = [t["id"] for t in resolve_train_pool()]
    assert len(ids) == len(set(ids))


def test_disjoint_from_both_eval_splits():
    # guard_disjoint raises AssertionError on any id clash or 8-gram overlap > 0.
    guard_disjoint(resolve_train_pool(), _load(HELDOUT_PATH), _load(PUBLIC_PATH))
