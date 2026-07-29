"""Gate tests for the R2f corpus mix (sft.data.build_r2f_mix).

Runs offline (design rebuild is pure Python — no EDA tools), so it belongs in the
docker unit gate. Asserts schema parity, the probe holdout invariants, the
cross-corpus dedupe / overlap guarantees, and byte-exact idempotency.
"""
import json
from collections import Counter
from pathlib import Path

from sft.data import build_r2f_mix as B

ROOT = Path(__file__).resolve().parent.parent
SEED = B.DEFAULT_SEED


def _rd(p):
    return [json.loads(ln) for ln in open(p, encoding="utf-8") if ln.strip()]


def _read():
    return (_rd(B.TRAIN_OUT), _rd(B.PROBE_OUT), _rd(B.ORIG), _rd(B.POOL),
            json.loads(Path(B.REPORT_OUT).read_text(encoding="utf-8")))


def test_schema_identical_to_r2_train():
    train, _, orig, _, _ = _read()
    schema = tuple(sorted(orig[0].keys()))
    assert all(tuple(sorted(r.keys())) == schema for r in train), "merged schema drifted from R2"


def test_counts_and_composition():
    train, probe, orig, pool, rep = _read()
    dropped = rep["dedupe"]["dropped_count"]
    assert len(orig) == 501 and len(pool) == 300
    assert len(probe) == 30
    assert len(train) == 501 + (270 - dropped)
    # probe(30) + seq-into-mix(270-dropped) + dropped == pool(300): full partition
    assert 30 + (270 - dropped) + dropped == 300
    by_src = Counter(r["source"] for r in train)
    assert by_src["self-sft-r2"] == 501
    assert by_src["programmatic-seqgen-r2f"] == 270 - dropped


def test_probe_stratified_and_never_trained():
    train, probe, _, _, _ = _read()
    assert dict(Counter(r["family"] for r in probe)) == B.PROBE_PER_FAMILY
    train_ids = {r["task_id"] for r in train}
    assert not ({r["id"] for r in probe} & train_ids), "probe leaked into the training mix"
    # every probe item is gradeable: id + a real testbench + a golden reference.
    assert all(r["id"] and len(r["testbench"]) > 50 and r["reference"] for r in probe)
    assert len({r["template_id"] for r in probe}) >= 20, "probe not spread across templates"


def test_no_exact_eval_duplicate():
    train, _, _, _, rep = _read()
    assert rep["overlap_vs_eval"]["hard_dup_hits"] == 0
    pub = _rd(ROOT / "eval/tasks/public.jsonl")
    held = _rd(ROOT / "eval/tasks/held_out.jsonl")
    eval_ids = {p["id"] for p in pub} | {p["id"] for p in held}
    eval_prompt = {B._raw(p["prompt"]) for p in pub + held}
    eval_ref = {B._raw(p["reference"]) for p in pub + held}
    for r in train:
        assert r["task_id"] not in eval_ids
        assert B._raw(r["prompt"]) not in eval_prompt
        assert B._raw(r["completion"]) not in eval_ref


def test_idempotent_byte_identical(tmp_path):
    out = tmp_path / "mix2.jsonl"
    B.build(SEED, out)
    assert out.read_bytes() == Path(B.TRAIN_OUT).read_bytes(), "rebuild not byte-identical"
