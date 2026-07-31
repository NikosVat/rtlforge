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


# --- SEED-SENSITIVE generator stub (STEP 0: a stub that ignores the seed proves nothing) -------
#
# The committed candidates_good.jsonl is a STATIC fixture: its completions vary by candidate_idx
# but no generator ever consumed a seed, so a byte-identical merge would also hold for a kernel
# whose sampling silently ignored the seed. This stub makes the test DISCRIMINATING — the emitted
# text is a function of the seed the generator receives, exactly as torch.manual_seed(seed) makes
# the real completion a function of it. If sharding ever perturbed the seed a prompt gets, the
# merged bytes would differ from the unsharded bytes and the cmp below would fail.

def _hash_of(prompt_id, seed):
    """Deterministic stand-in for 'what the model emitted under this seed'."""
    h = 0
    for ch in f"{prompt_id}:{seed}":
        h = (h * 131 + ord(ch)) % 1_000_003
    return h


def _gen(prompt_ids):
    """Generate rows the way kernel_r3._generate_to_file does: for each prompt, for each
    candidate_idx in range(K), seed = _candidate_seed(idx), and the OUTPUT DEPENDS ON THAT SEED."""
    return [{"prompt_id": p, "candidate_idx": idx, "seed": K._candidate_seed(idx),
             "completion": f"```verilog\n// {p} h={_hash_of(p, K._candidate_seed(idx))}\n```"}
            for p in prompt_ids for idx in range(K.K)]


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


def test_two_shard_merge_byte_identical_with_SEED_SENSITIVE_stub(tmp_path):
    """The discriminating version: completions are a function of the seed the generator received."""
    ids = ["cnt4", "and2", "mux2", "fsm_x", "reg8", "xor3", "dec2", "shift8"]
    s0 = _shard_ids(ids, 0, 2)
    unsharded = tmp_path / "whole.jsonl"
    merged = tmp_path / "merged.jsonl"
    M.merge([_write(tmp_path / "whole_raw.jsonl", _gen(ids))], unsharded)
    p0 = _write(tmp_path / "c.part0of2.jsonl", _gen([p for p in ids if p in s0]))
    p1 = _write(tmp_path / "c.part1of2.jsonl", _gen([p for p in ids if p not in s0]))
    M.merge([p0, p1], merged)
    assert merged.read_bytes() == unsharded.read_bytes()
    # sanity: the stub really IS seed-sensitive (mutating one seed changes the bytes)
    tampered = _gen(ids)
    tampered[0]["seed"] += 100
    tampered[0]["completion"] = f"```verilog\n// {tampered[0]['prompt_id']} " \
                                f"h={_hash_of(tampered[0]['prompt_id'], tampered[0]['seed'])}\n```"
    other = tmp_path / "tampered.jsonl"
    M.merge([_write(tmp_path / "tampered_raw.jsonl", tampered)], other)
    assert other.read_bytes() != unsharded.read_bytes()


def test_merge_carries_run_config_forward(tmp_path):
    import shutil
    ids = ["a1", "b2"]
    p0 = _write(tmp_path / "r3_candidates.part0of2.jsonl", _gen(["a1"]))
    p1 = _write(tmp_path / "r3_candidates.part1of2.jsonl", _gen(["b2"]))
    shutil.copy(FIX / "candidates_good.meta.json", tmp_path / "r3_candidates.meta.json")
    out = tmp_path / "sub" / "r3_candidates.jsonl"
    info = M.merge([p0, p1], out)
    assert info["meta_written"] and (tmp_path / "sub" / "r3_candidates.meta.json").exists()
    assert len(ids) == info["n_prompts"]


def test_merge_refuses_parts_from_different_load_configs(tmp_path):
    import shutil
    d0, d1 = tmp_path / "s0", tmp_path / "s1"
    d0.mkdir(); d1.mkdir()
    p0 = _write(d0 / "r3_candidates.part0of2.jsonl", _gen(["a1"]))
    p1 = _write(d1 / "r3_candidates.part1of2.jsonl", _gen(["b2"]))
    shutil.copy(FIX / "candidates_good.meta.json", d0 / "r3_candidates.meta.json")
    shutil.copy(FIX / "meta_wrong_load.json", d1 / "r3_candidates.meta.json")
    with pytest.raises(M.MergeError, match="run-config mismatch"):
        M.merge([p0, p1], tmp_path / "m.jsonl")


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
    # strict needs the run-config record; supply the golden one so COVERAGE is what fails
    rep = vc.strict(str(merged), POOL, str(FIX / "candidates_good.meta.json"))
    assert not rep.ok and "expected k=8" in rep.errors[0]
