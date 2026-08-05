"""R2f-1 tests for the programmatic sequential-corpus generator (sft/gen/seqgen).

Structural tests (schema, family targets, caps, overlap, invariants, idempotence)
read the committed pool and run anywhere. Verifier-backed tests (re-verify from
scratch, mutation non-vacuity, real-run determinism) need iverilog/vvp/yosys and
so SKIP on hosts without them — they run inside rtlforge-verifier:r0.
"""
import json
import os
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


# --- R2f-1b audit: prove the gate is FALSIFIABLE (a gate that can't fail is not
# a gate). The re-verify path must (1) ignore its own recorded answer key,
# (2) reject broken RTL, (3) enforce the hard timeout, (4) run hermetically. ---


@needs_eda
def test_reverify_ignores_recorded_fields(pool):
    """Poison every recorded verdict (tests_passed/latches/synthesizes) and hand
    that to the re-verify path. The recomputed signal must be UNCHANGED (still
    100% pass) — if it flips, the path is reading its own answer key, not the tools."""
    import copy
    step = max(1, len(pool) // 40)
    sample = copy.deepcopy(pool[::step][:40])
    for r in sample:
        r["tests_passed"] = False
        r["latches"] = 99
        r["synthesizes"] = False
    for r in sample:
        d = sg.design_from_record(r)
        sig = sg.real_grader(d.rtl, d.testbench)
        assert sig["tests_passed"], f"{r['task_id']}: recompute ignored, read recorded False"
        assert sig["synthesizes"], f"{r['task_id']}: recompute ignored, read recorded False"
        assert not sig["latches_inferred"], f"{r['task_id']}: recompute ignored recorded latch"


@needs_eda
def test_reverify_rejects_negative_controls(pool):
    """Three broken variants built from REAL pooled goldens MUST fail re-verify.
    C1 empty module (same ports, no logic); C2 FSM next-state transition deleted
    (frozen in reset state); C3 reset branch inverted (the generator's own mutant)."""
    # C1 — empty module with the same port list: outputs undriven (x) => mismatch.
    d0 = sg.design_from_record(pool[0])
    L = [f"module {d0.dut_top} (", "    input wire clk,"]
    for nm, w in d0.in_ports:
        L.append(f"    input wire {sg.vec(w)} {nm},")
    L.append(",\n".join(f"    output reg {sg.vec(w)} {nm}" for nm, w in d0.out_ports))
    L.append(");\nendmodule\n")
    empty = "\n".join(L)
    c1 = sg.real_grader(empty, d0.testbench)
    assert not c1["tests_passed"], f"C1 {d0.dut_top}: empty-module control MUST fail"

    # C2 — delete an FSM's forward transitions (state frozen at reset). Pick the
    # first fsm item whose golden output varies, so a stuck FSM is guaranteed to
    # diverge somewhere in the run.
    c2 = None
    for r in pool:
        if r["family"] != "fsm":
            continue
        d = sg.design_from_record(r)
        if len({tuple(sorted(e.items())) for e in d.expected}) > 1:
            c2 = (r, d)
            break
    assert c2, "no fsm item with varying output to build C2 from"
    r2, d2 = c2
    frozen = d2.rtl.replace("state <= nstate;", "state <= state;")
    assert frozen != d2.rtl, f"C2 {r2['task_id']}: expected a next-state line to delete"
    s2 = sg.real_grader(frozen, d2.testbench)
    assert not s2["tests_passed"], f"C2 {r2['task_id']}: frozen-FSM control MUST fail"

    # C3 — reset branch inverted: the generator's own mutant_rtl, which admission
    # already proved fails. Re-prove it here through the same re-verify path.
    s3 = sg.real_grader(d0.mutant_rtl, d0.testbench)
    assert not s3["tests_passed"], f"C3 {d0.dut_top}: reset-inverted control MUST fail"


@needs_eda
def test_reverify_enforces_timeout(pool):
    """A non-terminating testbench must hit the hard timeout and be reported as a
    failure — not hang, not pass. Assert elapsed < timeout + slack (killed, not run)."""
    import time
    from rtlforge.verifier import evaluate
    d = sg.design_from_record(pool[0])
    hang_tb = "`timescale 1ns/1ps\nmodule tb;\n  initial begin\n    forever #5;\n  end\nendmodule\n"
    t = 2.0
    t0 = time.perf_counter()
    r = evaluate(d.rtl, hang_tb, timeout_s=t)
    elapsed = time.perf_counter() - t0
    assert not r.tests_passed, "non-terminating TB must NOT pass"
    assert r.timed_out, "non-terminating TB must be reported timed_out"
    assert elapsed < t + 8.0, f"elapsed {elapsed:.1f}s: timeout not enforced (hung)"


@needs_eda
def test_reverify_is_hermetic():
    """Prove --network none is ACTUALLY in effect at runtime (not asserted from a
    constant): an outbound connection must be unreachable. Fails loudly if the
    verifier suite is run in-container WITHOUT isolation."""
    import socket
    try:
        with socket.create_connection(("8.8.8.8", 53), timeout=2.0):
            reachable = True
    except OSError:
        reachable = False
    assert not reachable, "outbound network reachable — runner is NOT hermetic (need --network none)"


@needs_eda
def test_full_pool_reverifies_and_emit_audit(pool):
    """STEP 3+4 audit artifact. Re-verify the 40-item gate sample (timing every
    real subprocess) AND the full 300-item pool from scratch; emit
    sft/data/r2f_reverify_audit.json. Asserts 3 subprocess spawns/item (the gate
    is not vacuous) and that the whole pool re-verifies clean."""
    import subprocess as _sp
    import time
    from collections import Counter

    import rtlforge.verifier.core as core

    calls = []
    orig = core._run

    def timed(cmd, cwd, timeout):
        t0 = time.perf_counter()
        r = orig(cmd, cwd, timeout)
        calls.append([cmd[0], round((time.perf_counter() - t0) * 1000, 2)])
        return r

    core._run = timed
    try:
        step = max(1, len(pool) // 40)
        sample = pool[::step][:40]
        per_item = []
        t0 = time.perf_counter()
        for r in sample:
            base = len(calls)
            d = sg.design_from_record(r)
            sig = sg.real_grader(d.rtl, d.testbench)
            ms = {"iverilog": None, "vvp": None, "yosys": None}
            for tool, dt in calls[base:]:
                ms[tool] = dt
            per_item.append({"task_id": r["task_id"], "family": r["family"],
                             "compile_ms": ms["iverilog"], "sim_ms": ms["vvp"],
                             "synth_ms": ms["yosys"], "tests_passed": sig["tests_passed"],
                             "synthesizes": sig["synthesizes"],
                             "latches_inferred": sig["latches_inferred"]})
        sample_wall = time.perf_counter() - t0
        sample_calls = list(calls)

        full_fail = []
        t1 = time.perf_counter()
        for r in pool:
            d = sg.design_from_record(r)
            sig = sg.real_grader(d.rtl, d.testbench)
            if not (sig["tests_passed"] and sig["synthesizes"]
                    and not sig["latches_inferred"]):
                full_fail.append({"task_id": r["task_id"], "family": r["family"],
                                  "template_id": r["template_id"],
                                  "params": r["params"], **sig})
        full_wall = time.perf_counter() - t1
    finally:
        core._run = orig

    def _ver(cmd):
        try:
            p = _sp.run(cmd, capture_output=True, text=True, timeout=15)
            return (p.stdout + p.stderr).strip().splitlines()[0]
        except Exception as e:  # noqa: BLE001
            return f"<{e}>"

    audit = {
        "sample_size": len(sample),
        "subprocess_invocations": len(sample_calls),
        "per_tool_invocations": dict(Counter(c[0] for c in sample_calls)),
        "total_wall_clock_s": round(sample_wall, 3),
        "per_item": per_item,
        "full_pool": {"n": len(pool), "passes": len(pool) - len(full_fail),
                      "failures": full_fail, "wall_clock_s": round(full_wall, 3)},
        "tools": {"iverilog": _ver(["iverilog", "-V"]),
                  "yosys": _ver(["yosys", "-V"])},
    }
    # R3-2v: OPT-IN. The hermetic gate mounts the repo READ-WRITE, so re-emitting this on every run
    # left the working tree dirty with timing-only drift (wall_clock_s / compile_ms / sim_ms /
    # synth_ms) and cost two units a false "uncommitted change" flag — R3-2u reported it, R3-2v
    # traced it here. The audit is a RECORD, not a gate input: the two asserts below are the gate
    # and they still run every time. Refresh the file deliberately, never as a side effect:
    #     R2F_EMIT_AUDIT=1 pytest tests/test_r2f_seqgen.py -k reverifies_and_emit_audit
    if os.environ.get("R2F_EMIT_AUDIT") == "1":
        (ROOT / "sft" / "data" / "r2f_reverify_audit.json").write_text(
            json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    assert len(sample_calls) == 3 * len(sample), (
        f"expected 3 real subprocs/item, got {len(sample_calls)} — gate may be vacuous")
    assert not full_fail, f"full-pool re-verify FAILURES: {full_fail}"
