"""Host tests for the R2b sampler + training-pool guard. No GPU, deterministic.

The sampler is exercised with a fake generate_fn (sft.train_fixtures) over 2
fixture training tasks; the real vLLM path is never imported.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from bake.gen import load_tasks
from bake.prompts import build_prompt, extract_rtl
from sft.sample_completions import BASE_MODEL_ID, BASE_SEED, render, sample_completions
from sft.train_fixtures import (GOOD_RAW, TRAIN_TASKS, make_fake_generate_fn,
                                to_build_rows)
from sft.train_pool import guard_disjoint, resolve_train_pool

ROOT = Path(__file__).resolve().parent.parent
HELDOUT = ROOT / "eval" / "tasks" / "held_out.jsonl"
PUBLIC = ROOT / "eval" / "tasks" / "public.jsonl"
SMOKE_FIXTURE = ROOT / "sft" / "fixtures" / "smoke_raw_completions.jsonl"
N = 4

ROW_KEYS = {"task_id", "split", "sample_index", "rendered_prompt", "raw_completion",
            "extracted_rtl", "temperature", "top_p", "max_new_tokens", "dtype", "seed",
            "base_model_id", "base_model_sha"}


def _sample(tmp_path):
    return sample_completions(TRAIN_TASKS, make_fake_generate_fn(), n=N,
                              base_model_sha="test-sha", out_path=tmp_path / "raw.jsonl")


def test_row_count_and_schema(tmp_path):
    rows = _sample(tmp_path)
    assert len(rows) == N * len(TRAIN_TASKS)
    for r in rows:
        assert set(r) == ROW_KEYS
        assert r["split"] == "train"
        assert r["base_model_id"] == BASE_MODEL_ID
        assert r["base_model_sha"] == "test-sha"
        assert r["max_new_tokens"] == 1024 and r["dtype"] == "float16"


def test_greedy_is_index_0_and_seeds_recorded(tmp_path):
    rows = _sample(tmp_path)
    for t in TRAIN_TASKS:
        trows = sorted((r for r in rows if r["task_id"] == t["id"]),
                       key=lambda r: r["sample_index"])
        assert trows[0]["sample_index"] == 0
        assert trows[0]["temperature"] == 0.0 and trows[0]["top_p"] == 1.0   # greedy
        for i, r in enumerate(trows):
            assert r["seed"] == BASE_SEED + i
            if i > 0:
                assert r["temperature"] == 0.8 and r["top_p"] == 0.95        # nucleus


def test_template_parity():
    for t in TRAIN_TASKS:
        assert render(t) == build_prompt(t)


def test_extraction_parity(tmp_path):
    rows = _sample(tmp_path)
    for r in rows:
        assert r["extracted_rtl"] == extract_rtl(r["raw_completion"])[0]


def test_written_file_roundtrips(tmp_path):
    _sample(tmp_path)
    lines = (tmp_path / "raw.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == N * len(TRAIN_TASKS)
    assert all(set(json.loads(ln)) == ROW_KEYS for ln in lines)


def test_guard_raises_on_heldout_id():
    held = load_tasks(HELDOUT)
    poisoned = TRAIN_TASKS + [held[0]]           # inject a held-out task into the pool
    with pytest.raises(AssertionError):
        guard_disjoint(poisoned, held, load_tasks(PUBLIC))


def test_guard_passes_clean_pool():
    guard_disjoint(TRAIN_TASKS, load_tasks(HELDOUT), load_tasks(PUBLIC))  # overlap 0, no raise


def test_real_pool_populated():
    # R2c authored eval/tasks/train.jsonl, so the pool is no longer empty and
    # resolve_train_pool returns the guarded corpus instead of raising EmptyTrainPool.
    assert len(resolve_train_pool()) >= 80


def test_smoke_fixture_is_step4_completions():
    """Linkage: the committed smoke fixture == the fake sampler's rows (at the
    fixture's n=2) adapted to build_dataset schema, so the step-5 gate really
    consumes step-4 completions."""
    rows = sample_completions(TRAIN_TASKS, make_fake_generate_fn(), n=2,
                              base_model_sha="fixture-sha", out_path=None)
    expected = to_build_rows(rows, TRAIN_TASKS)
    committed = [json.loads(ln) for ln in
                 SMOKE_FIXTURE.read_text(encoding="utf-8").splitlines()]
    assert committed == expected
    # at least one passing (greedy good) completion is present for the gate
    assert any(r["completion"] == extract_rtl(GOOD_RAW)[0] for r in committed)
