"""R2f-1 tests for the programmatic sequential-corpus generator (sft/gen/seqgen).

Structural tests (schema, family targets, caps, overlap, invariants, idempotence)
read the committed pool and run anywhere. Verifier-backed tests (re-verify from
scratch, mutation non-vacuity, real-run determinism) need iverilog/vvp/yosys and
so SKIP on hosts without them — they run inside rtlforge-verifier:r0.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sft.gen import seqgen as sg

ROOT = Path(__file__).resolve().parent.parent
POOL = ROOT / "sft" / "data" / "r2f_seq_pool.jsonl"
REPORT = ROOT / "sft" / "data" / "r2f_seq_pool.report.json"
TRAIN = ROOT / "sft" / "data" / "train.jsonl"
SEED = 20260729

HAVE_EDA = all(shutil.which(t) for t in ("iverilog", "vvp", "yosys"))
needs_eda = pytest.mark.skipif(
    not HAVE_EDA, reason="requires iverilog/vvp/yosys (run in verifier container)")


def _load(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


@pytest.fixture(scope="module")
def pool():
    assert POOL.exists(), f"missing committed pool {POOL} — run sft.gen.seqgen first"
    return _load(POOL)


# --- schema ------------------------------------------------------------------

def test_schema_matches_real_train_plus_provenance(pool):
    train = _load(TRAIN)
    train_keys = set(train[0].keys())
    assert all(set(r.keys()) == train_keys for r in train)
    expected = train_keys | set(sg.PROVENANCE_KEYS)
    for r in pool:
        assert set(r.keys()) == expected, (
            f"{r.get('task_id')}: keys {sorted(r.keys())} != {sorted(expected)}")


def test_provenance_values(pool):
    for r in pool:
        assert r["source"] == sg.SOURCE
        assert r["verifier"] == sg.VERIFIER
        assert r["family"] in sg.FAMILY_ORDER
        assert r["category"] == sg.FAMILY_CATEGORY[r["family"]]
        assert isinstance(r["params"], dict)
        assert isinstance(r["seed"], int)


# --- family targets / caps / diversity --------------------------------------

def test_family_targets_met(pool):
    from collections import Counter
    got = Counter(r["family"] for r in pool)
    for fam, target in sg.FAMILY_TARGETS.items():
        assert got[fam] >= target, f"{fam}: {got[fam]} < target {target}"


def test_per_template_cap_respected(pool):
    from collections import Counter
    per = Counter((r["family"], r["template_id"]) for r in pool)
    for key, n in per.items():
        assert n <= sg.CAP_PER_TEMPLATE, f"{key}: {n} > cap {sg.CAP_PER_TEMPLATE}"


def test_distinct_template_ids_at_least_6_per_family(pool):
    from collections import defaultdict
    tids = defaultdict(set)
    for r in pool:
        tids[r["family"]].add(r["template_id"])
    for fam in sg.FAMILY_ORDER:
        assert len(tids[fam]) >= 6, f"{fam}: only {len(tids[fam])} distinct template_ids"


def test_task_ids_unique(pool):
    ids = [r["task_id"] for r in pool]
    assert len(ids) == len(set(ids)), "duplicate task_id in pool"


# --- invariants: 100% verified pass, no latch -------------------------------

def test_pool_invariants_all_pass_no_latch(pool):
    assert pool, "empty pool"
    for r in pool:
        assert r["tests_passed"] is True, f"{r['task_id']}: tests_passed != True"
        assert r["latches"] == 0, f"{r['task_id']}: latches != 0"
        assert r["synthesizes"] is True, f"{r['task_id']}: synthesizes != True"


# --- overlap guard: ZERO hits vs BOTH eval splits ---------------------------

def test_overlap_guard_zero_hits_and_no_exact_dup(pool):
    public = _load(sg.PUBLIC_PATH)
    held = _load(sg.HELDOUT_PATH)
    guard = sg.OverlapGuard(public, held)
    for r in pool:
        spec, rtl, tid = r["prompt"], r["completion"], r["task_id"]
        assert not guard.hard_dup(tid, spec, rtl), f"{tid}: exact eval duplicate"
        ov_pub, ov_held = guard.sims(spec, rtl)
        assert ov_pub <= sg.OVERLAP_THRESHOLD, f"{tid}: public overlap {ov_pub} hit"
        assert ov_held <= sg.OVERLAP_THRESHOLD, f"{tid}: held overlap {ov_held} hit"


def test_pool_task_ids_disjoint_from_eval_ids(pool):
    eval_ids = ({p["id"] for p in _load(sg.PUBLIC_PATH)}
                | {p["id"] for p in _load(sg.HELDOUT_PATH)})
    pool_ids = {r["task_id"] for r in pool}
    assert not (pool_ids & eval_ids), f"task_id collides with eval id: {pool_ids & eval_ids}"


# --- idempotence -------------------------------------------------------------

def test_dump_is_idempotent_never_appends(pool):
    """Re-writing the pool overwrites cleanly (write_text) — never grows."""
    import tempfile
    text = sg.dump_jsonl(pool)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "out.jsonl"
        p.write_text(text, encoding="utf-8", newline="\n")
        first = p.read_bytes()
        p.write_text(text, encoding="utf-8", newline="\n")
        second = p.read_bytes()
        assert first == second
        assert second.count(b"\n") == len(pool)


# --- candidate build determinism (host-safe, no verifier) -------------------

def test_candidate_build_deterministic():
    a = sg.build_candidates(SEED, sg.FAMILY_ORDER)
    b = sg.build_candidates(SEED, sg.FAMILY_ORDER)
    assert len(a) == len(b)

    def key(c):
        return (c.family, c.template_id, c.design.dut_top, c.design.rtl,
                c.design.mutant_rtl, c.design.spec, c.design.testbench)

    assert [key(x) for x in a] == [key(x) for x in b]


# --- reconstruct-from-record fidelity (host-safe) ---------------------------

def test_reconstruct_matches_committed_rtl(pool):
    for r in pool:
        d = sg.design_from_record(r)
        assert d.rtl == r["completion"], f"{r['task_id']}: rebuilt rtl != committed"
        assert d.dut_top == r["task_id"]


# --- verifier-backed (skip without EDA tools) -------------------------------

@needs_eda
def test_generate_deterministic_bytes(tmp_path):
    """A fresh real run is byte-identical to the committed pool + report."""
    out = tmp_path / "pool.jsonl"
    rep = tmp_path / "pool.report.json"
    rc = subprocess.call([sys.executable, "-m", "sft.gen.seqgen", "--seed", str(SEED),
                          "--out", str(out), "--report", str(rep)], cwd=str(ROOT))
    assert rc == 0
    assert out.read_bytes() == POOL.read_bytes(), "jsonl not byte-identical to committed run"
    assert rep.read_bytes() == REPORT.read_bytes(), "report not byte-identical"


@needs_eda
def test_mutation_check_sample_fails(pool):
    """Fixed sample of 8: the deliberately mutated golden MUST fail the testbench."""
    sample = pool[::len(pool) // 8][:8]
    assert len(sample) == 8
    for r in sample:
        d = sg.design_from_record(r)
        g = sg.real_grader(d.rtl, d.testbench)
        m = sg.real_grader(d.mutant_rtl, d.testbench)
        assert g["tests_passed"], f"{r['task_id']}: golden should pass"
        assert not m["tests_passed"], f"{r['task_id']}: mutant should FAIL (vacuous TB)"


@needs_eda
def test_pool_reverifies_offline(pool):
    """Re-verify a fixed 40-item sample from scratch in the hermetic runner;
    assert 100% tests_passed (and synth-clean, no latch)."""
    step = max(1, len(pool) // 40)
    sample = pool[::step][:40]
    assert len(sample) == 40
    for r in sample:
        d = sg.design_from_record(r)
        sig = sg.real_grader(d.rtl, d.testbench)
        assert sig["tests_passed"], f"{r['task_id']}: re-verify tests_passed False"
        assert sig["synthesizes"], f"{r['task_id']}: re-verify synth False"
        assert not sig["latches_inferred"], f"{r['task_id']}: re-verify latch inferred"
