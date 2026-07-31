"""R3-2c STEP 3 — sharded generation must be a true partition of the pool that merges back to
BYTE-IDENTICAL output vs the unsharded run, and a truncated part must be caught by --strict
coverage rather than silently accepted. Host-only (no GPU/yosys); part of the offline docker gate.
"""
import json
from pathlib import Path

import pytest

import sft.pref.validate_candidates as vc
from sft.kaggle import kernel_r3 as K
from sft.pref import merge_candidates as M

FIX = Path(__file__).parent / "fixtures" / "r3"
GOOD = FIX / "candidates_good.jsonl"          # 2 prompts (stub_and2, stub_fsm_x) x k=8
POOL = str(FIX / "pool_stub.jsonl")


def _rows(path):
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]


def _shard_ids(prompt_ids, i, n):
    pool = [{"task_id": p} for p in prompt_ids]
    return {p["task_id"] for p in K._shard_pool(pool, (i, n))}


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def test_two_shard_partition_is_disjoint_and_complete():
    ids = sorted({r["prompt_id"] for r in _rows(GOOD)})
    s0, s1 = _shard_ids(ids, 0, 2), _shard_ids(ids, 1, 2)
    assert s0.isdisjoint(s1)
    assert s0 | s1 == set(ids)


def test_two_shard_merge_byte_identical_to_unsharded(tmp_path):
    rows = _rows(GOOD)
    ids = sorted({r["prompt_id"] for r in rows})
    s0 = _shard_ids(ids, 0, 2)
    part0 = _write(tmp_path / "c.part0of2.jsonl", [r for r in rows if r["prompt_id"] in s0])
    part1 = _write(tmp_path / "c.part1of2.jsonl", [r for r in rows if r["prompt_id"] not in s0])

    unsharded = tmp_path / "unsharded.jsonl"
    merged = tmp_path / "merged.jsonl"
    M.merge([str(GOOD)], unsharded)               # canonical single-part output
    M.merge([part0, part1], merged)               # canonical two-shard output
    assert merged.read_bytes() == unsharded.read_bytes()


def test_merge_hard_fails_on_duplicate_key(tmp_path, capsys):
    code = M.main(["--parts", str(GOOD), str(GOOD), "--out", str(tmp_path / "m.jsonl")])
    assert code == 1
    with pytest.raises(M.MergeError, match="duplicate"):
        M.merge([str(GOOD), str(GOOD)], tmp_path / "m2.jsonl")


def test_merge_flags_conflicting_duplicate(tmp_path):
    a = _write(tmp_path / "a.jsonl",
               [{"prompt_id": "p", "candidate_idx": 0, "seed": K.SAMPLING_SEED, "completion": "x"}])
    b = _write(tmp_path / "b.jsonl",
               [{"prompt_id": "p", "candidate_idx": 0, "seed": K.SAMPLING_SEED, "completion": "Y"}])
    with pytest.raises(M.MergeError, match="CONFLICTING duplicate"):
        M.merge([a, b], tmp_path / "m.jsonl")


def test_truncated_part_caught_by_strict_not_silently_accepted(tmp_path):
    rows = _rows(GOOD)
    ids = sorted({r["prompt_id"] for r in rows})
    s0 = _shard_ids(ids, 0, 2)
    part0 = [r for r in rows if r["prompt_id"] in s0]
    part1 = [r for r in rows if r["prompt_id"] not in s0]
    # simulate a killed shard: drop the last 3 candidates of part1's prompt
    p0 = _write(tmp_path / "c.part0of2.jsonl", part0)
    p1 = _write(tmp_path / "c.part1of2.jsonl", part1[:-3])

    merged = tmp_path / "merged.jsonl"
    M.merge([p0, p1], merged)                     # merge SUCCEEDS (no dup) — coverage is not its job
    rep = vc.strict(str(merged), POOL)            # the strict gate MUST catch the short prompt
    assert not rep.ok and "expected k=8" in rep.errors[0]
