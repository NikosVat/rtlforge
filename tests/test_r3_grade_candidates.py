"""R3-3a — tests for the candidate grading runner, on committed fixtures (never the real 656).

Two tiers, on purpose:

  * contract/refusal/schema tests run EVERYWHERE — they never invoke the verifier;
  * grading tests need iverilog + vvp + yosys and so are skipped where yosys is absent. That is
    the HOST (which has iverilog and vvp but no yosys), not the R0 image, so the hermetic gate is
    where they actually execute. They are NOT marked host_only: that marker means the opposite
    (green on host, absent in the image), and mislabelling them would hide them from the gate.

The fixture (tests/fixtures/r3_grade_fixture_preds.jsonl, 5 rows) exercises every verdict the
contract can emit: PASS, FAIL, an abstention recorded as FAIL, TIMEOUT (a zero-delay loop that
stalls simulation time so the testbench's $finish is unreachable), and ERROR (a prompt_id with no
testbench in the pool).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_grade_candidates as G  # noqa: E402

FIXTURE = ROOT / "tests/fixtures/r3_grade_fixture_preds.jsonl"
CONTRACT = json.loads((ROOT / "docs/specs/r3_grade_contract.json").read_text(encoding="utf-8"))

needs_verifier = pytest.mark.skipif(
    shutil.which("yosys") is None or shutil.which("iverilog") is None,
    reason="needs the full R0 verifier toolchain (iverilog + vvp + yosys); runs in the R0 image")


def _grade(out_dir, preds=FIXTURE, strict=True):
    argv = ["--preds", str(preds), "--out-dir", str(out_dir)]
    return G.main(argv + (["--strict"] if strict else []))


# --- contract pins (no verifier needed) --------------------------------------

def test_frozen_module_shas_match_the_contract():
    """The pinned row grader really is the bytes the contract froze — including r3_verdict.py,
    which this unit does NOT run and pins only so the 'stayed unrun' claim is checkable."""
    for name, e in CONTRACT["the_frozen_module_this_unit_runs"].items():
        if not isinstance(e, dict) or "path" not in e:
            continue
        assert G._sha_text(ROOT / e["path"]) == e["sha256"], \
            f"{name} ({e['path']}) drifted from its pinned freeze"


def test_fixture_and_preds_pins_hold():
    for name in ("preds", "ingest_receipt", "fixture_preds"):
        e = CONTRACT["inputs"][name]
        assert G._sha_of(e, ROOT / e["path"]) == e["sha256"], f"{name} sha256 moved"


def test_contract_declares_no_threshold_and_no_referent():
    """The contract is a mechanism, not a gate: no bar, and the referent is an explicit non-goal."""
    blob = json.dumps(CONTRACT)
    assert CONTRACT["thresholds"].startswith("NONE")
    assert any("referent" in g.lower() for g in CONTRACT["non_goals"])
    assert "r3_pair_yield_contract" not in blob, "the blind yield gate must not be referenced here"


def test_timeout_comes_from_the_verifier_not_from_here():
    """Cited, not invented: the value is read off rtlforge.verifier.core.evaluate's own default."""
    import inspect

    from rtlforge.verifier import core as vcore
    assert G._timeout_s() == inspect.signature(vcore.evaluate).parameters["timeout_s"].default
    assert G._timeout_s() == CONTRACT["hermeticity"]["per_item_timeout_s"]


def test_refusal_on_mutated_preds_writes_nothing(tmp_path):
    """A one-byte-mutated fixture must hard-fail under --strict and leave the out-dir EMPTY."""
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(FIXTURE.read_bytes().replace(b"aoi22", b"aoi23", 1))
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        G.main(["--preds", str(bad), "--out-dir", str(out), "--strict"])
    assert not out.exists() or not any(out.iterdir()), "a refused run left an artifact behind"


def test_refusal_when_the_declared_fixture_bytes_move(tmp_path, monkeypatch):
    """The pin, not the path, is what refuses: same admissible path, wrong bytes -> exit non-zero."""
    contract = json.loads(json.dumps(CONTRACT))
    contract["inputs"]["fixture_preds"]["sha256"] = "0" * 64
    (tmp_path / "c.json").write_text(json.dumps(contract), encoding="utf-8")
    monkeypatch.setattr(G, "CONTRACT", tmp_path / "c.json")
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        G.main(["--preds", str(FIXTURE), "--out-dir", str(out), "--strict"])
    assert not out.exists() or not any(out.iterdir())


# --- grading (R0 image) ------------------------------------------------------

@needs_verifier
def test_schema_sorted_order_and_lf_endings(tmp_path):
    assert _grade(tmp_path) == 0
    raw = (tmp_path / "verdicts.jsonl").read_bytes()
    assert b"\r" not in raw, "CRLF in verdicts.jsonl — the contract pins LF"
    assert raw.endswith(b"\n")
    rows = [json.loads(ln) for ln in raw.decode("utf-8").splitlines()]
    assert len(rows) == CONTRACT["inputs"]["fixture_preds"]["n_rows"]
    assert rows == sorted(rows, key=lambda v: (v["problem_id"], v["sample_idx"]))
    for v in rows:
        assert set(CONTRACT["verdict_row_schema"]["keys"]) <= set(v)
        assert v["verdict"] in {"PASS", "FAIL", "TIMEOUT", "ERROR"}
        assert v["verifier_exit"] == G.VERDICT_EXIT[v["verdict"]]
        assert len(v["completion_sha256"]) == 64
    src = {(r["prompt_id"], r["candidate_idx"]): r for r in
           (json.loads(ln) for ln in FIXTURE.read_text(encoding="utf-8").splitlines())}
    for v in rows:                      # the adapter mapped the right row to the right verdict
        c = src[(v["problem_id"], v["sample_idx"])]
        assert v["shard_run_id"] == c["shard_run_id"]
        assert v["completion_sha256"] == hashlib.sha256(c["completion"].encode("utf-8")).hexdigest()


@needs_verifier
def test_every_verdict_kind_is_recorded_not_dropped(tmp_path):
    """TIMEOUT and ERROR are verdicts. Neither may vanish, and neither may become FAIL."""
    assert _grade(tmp_path) == 0
    by = {(v["problem_id"], v["sample_idx"]): v for v in
          (json.loads(ln) for ln in (tmp_path / "verdicts.jsonl").read_text().splitlines())}
    assert by[("aoi22", 0)]["verdict"] == "PASS"
    assert by[("aoi22", 1)]["verdict"] == "FAIL"
    assert by[("avg8u", 0)]["verdict"] == "FAIL" and by[("avg8u", 0)]["abstained"] is True
    assert by[("avg8u", 1)]["verdict"] == "TIMEOUT", "a stalled simulation must not read as FAIL"
    assert by[("zzz_absent_prompt", 0)]["verdict"] == "ERROR"
    assert by[("zzz_absent_prompt", 0)]["error"] == "KeyError"
    counts = json.loads((tmp_path / "grade_receipt.json").read_text())["counts"]
    assert counts == {"PASS": 1, "FAIL": 2, "TIMEOUT": 1, "ERROR": 1}


@needs_verifier
def test_timeout_stays_inside_the_bound(tmp_path):
    """The stalled row is KILLED, not waited on: its wall time is bounded by the verifier's own
    per-phase timeout across the three phases plus the kill grace."""
    assert _grade(tmp_path) == 0
    receipt = json.loads((tmp_path / "grade_receipt.json").read_text())
    ms = receipt["volatile"]["per_row_wall_ms"]["avg8u|1"]
    assert ms / 1000.0 < 3 * receipt["timeout_s"] + 10


@needs_verifier
def test_two_runs_are_byte_identical(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    assert _grade(a) == 0 and _grade(b) == 0
    assert (a / "verdicts.jsonl").read_bytes() == (b / "verdicts.jsonl").read_bytes()
    ra, rb = (json.loads((d / "grade_receipt.json").read_text()) for d in (a, b))
    for k in CONTRACT["determinism"]["volatile_keys"]:
        ra.pop(k)
        rb.pop(k)
    assert ra == rb, "the receipt differs outside the declared volatile keys"


@needs_verifier
def test_rerun_over_an_existing_out_dir_is_a_noop(tmp_path):
    assert _grade(tmp_path) == 0
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}
    assert _grade(tmp_path) == 0
    after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}
    assert before == after, "a no-op re-run rewrote an artifact"


@needs_verifier
def test_grading_completes_with_the_network_removed(tmp_path, monkeypatch):
    def no_sockets(*a, **k):
        raise AssertionError("the grading path opened a socket")
    monkeypatch.setattr(socket, "socket", no_sockets)
    monkeypatch.setattr(socket, "create_connection", no_sockets)
    assert _grade(tmp_path) == 0
    assert (tmp_path / "verdicts.jsonl").exists()
