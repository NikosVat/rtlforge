"""R2d host gate for the built SFT corpus (pure data checks, no docker).

Reads the committed sft/data/train.jsonl + manifest.json (produced by the real
verifier-graded build inside rtlforge-verifier:r0) and proves: schema validity,
disjointness from BOTH eval splits (id + the R2c 8-gram regression), manifest
self-consistency, per-category coverage, and byte-idempotency of the builder.
"""
from __future__ import annotations

import json

import pytest

from sft.build_corpus import (
    MANIFEST_PATH,
    OUT_PATH,
    RAW_PATH,
    SOURCE,
    VERIFIER,
    _dump_jsonl,
    build,
    load_raw,
)
from sft.train_pool import (
    HELDOUT_PATH,
    PUBLIC_PATH,
    _load,
    guard_disjoint,
    resolve_train_pool,
)

ROW_FIELDS = {"task_id", "category", "prompt", "completion",
              "source", "base_model_sha", "verifier"}


def _rows():
    return [json.loads(l) for l in OUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def _manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_train_jsonl_nonempty_and_schema_valid():
    rows = _rows()
    assert rows, "train.jsonl is empty"
    sha = _manifest()["base_model_sha"]
    for r in rows:
        assert set(r) == ROW_FIELDS, f"bad fields: {set(r) ^ ROW_FIELDS}"
        for f in ROW_FIELDS:
            assert str(r[f]).strip(), f"{r.get('task_id')}: empty {f}"
        assert r["source"] == SOURCE
        assert r["verifier"] == VERIFIER
        assert r["base_model_sha"] == sha


def test_disjoint_from_both_eval_splits():
    pool = resolve_train_pool()
    pool_ids = {t["id"] for t in pool}
    eval_ids = {t["id"] for t in _load(HELDOUT_PATH)} | {t["id"] for t in _load(PUBLIC_PATH)}
    kept_ids = {r["task_id"] for r in _rows()}
    assert kept_ids <= pool_ids, f"kept ids outside train pool: {kept_ids - pool_ids}"
    assert not (kept_ids & eval_ids), f"kept ids in eval splits: {kept_ids & eval_ids}"
    # R2c 8-gram regression — must stay 0 (raises on any id clash / overlap).
    guard_disjoint(pool, _load(HELDOUT_PATH), _load(PUBLIC_PATH))


def test_manifest_self_consistent():
    m, rows = _manifest(), _rows()
    assert m["kept_count"] == len(rows)
    assert m["raw_row_count"] == 80 * m["samples_per_task"]
    assert sum(m["drop_histogram"].values()) + m["kept_count"] == m["raw_row_count"]


def test_every_category_covered():
    categories = {t["category"] for t in resolve_train_pool()}
    assert len(categories) == 10, f"expected 10 categories, got {sorted(categories)}"
    per_cat = _manifest()["per_category_kept"]
    collapsed = [c for c in categories if per_cat.get(c, 0) < 1]
    assert not collapsed, f"categories with 0 kept samples: {collapsed}"


_FULL_PASS = dict(compiles=True, simulates=True, tests_passed=True,
                  synthesizes=True, latches_inferred=False)


def _fake_grader(task, completion, timeout):
    return _FULL_PASS


@pytest.mark.skipif(not RAW_PATH.exists(), reason="raw completions artifact absent")
def test_builder_is_byte_idempotent():
    # Same raw input + same (injected, deterministic) grade -> identical bytes.
    raw, tasks = load_raw(), resolve_train_pool()
    a, _ = build(raw, tasks, grader=_fake_grader, raw_sha256="x")
    b, _ = build(raw, tasks, grader=_fake_grader, raw_sha256="x")
    assert _dump_jsonl(a) == _dump_jsonl(b)
