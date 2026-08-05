"""R3-2p — offline tests for the determinism-screen ingest + frozen-selector application.

Synthetic fixtures built FROM the real (immutable) leg-A rows; no GPU, no network, no verifier.
Runs on the host AND in the docker gate. The invariant under test is that an INVALID screen never
reaches the classifier, and that a valid one reaches it unmodified.
"""
import json

import pytest

from sft.eval import r3_p1_protocol as P
from sft.eval import r3_screen_ingest as S


# ---------------------------------------------------------------- fixtures (from the real leg A)
def _leg_a_rows(n=P.SCREEN_N):
    base = S.leg_a_public()
    ids = [i for i in S.public_task_ids() if i in base][:n]
    return [base[i] for i in ids]


def _screen_rows(n=P.SCREEN_N):
    """A screen byte-identical to leg A — the DETERMINISTIC_4BIT case."""
    return [{"id": r["id"], "split": "public", "completion": r["completion"],
             "leg": r["leg"], "load_config": dict(r["load_config"])} for r in _leg_a_rows(n)]


def _write(tmp_path, rows, name="r3_screen_preds.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def _verify(tmp_path, rows, name="r3_screen_preds.jsonl"):
    return S.verify_screen(_write(tmp_path, rows, name), meta_path=tmp_path / "absent.json")


# ---------------------------------------------------------------- A. verify_screen hard fails
def test_verify_accepts_a_well_formed_screen(tmp_path):
    ver = _verify(tmp_path, _screen_rows())
    assert ver["n"] == P.SCREEN_N
    assert ver["load_config"]["load_in_4bit"] is True
    assert ver["load_config"]["double_quant"] is False        # D56
    assert ver["decode"] == {"do_sample": False, "gen_max_new_tokens": 1024}
    assert ver["decode_source"] == "kernel_constants" and ver["meta_present"] is False


def test_verify_rejects_load_in_4bit_false(tmp_path):
    rows = _screen_rows()
    rows[3]["load_config"]["load_in_4bit"] = False
    with pytest.raises(SystemExit, match="LOAD CONFIG DRIFT"):
        _verify(tmp_path, rows)


def test_verify_rejects_double_quant_true(tmp_path):
    """D56 pinned double_quant=False; a screen under True tests a different path."""
    rows = _screen_rows()
    rows[0]["load_config"]["double_quant"] = True
    with pytest.raises(SystemExit, match="LOAD CONFIG DRIFT"):
        _verify(tmp_path, rows)


def test_verify_rejects_a_different_device_map(tmp_path):
    rows = _screen_rows()
    rows[11]["load_config"]["device_map"] = "auto"            # leg A pinned "{'': 0}"
    with pytest.raises(SystemExit, match="LOAD CONFIG DRIFT"):
        _verify(tmp_path, rows)


def test_verify_rejects_a_missing_load_config(tmp_path):
    rows = _screen_rows()
    rows[2].pop("load_config")
    with pytest.raises(SystemExit, match="records no load_config"):
        _verify(tmp_path, rows)


def test_verify_rejects_a_task_id_outside_the_public_split(tmp_path):
    rows = _screen_rows()
    rows[5]["id"] = "definitely_not_a_public_task"
    with pytest.raises(SystemExit, match="not in the public split"):
        _verify(tmp_path, rows)


def test_verify_rejects_29_rows(tmp_path):
    with pytest.raises(SystemExit, match="expected exactly 30"):
        _verify(tmp_path, _screen_rows(P.SCREEN_N - 1), "screen_29.jsonl")


def test_verify_rejects_31_rows(tmp_path):
    with pytest.raises(SystemExit, match="expected exactly 30"):
        _verify(tmp_path, _screen_rows(P.SCREEN_N + 1), "screen_31.jsonl")


def test_verify_rejects_duplicate_task_ids(tmp_path):
    rows = _screen_rows()
    rows[9] = dict(rows[8])                      # 30 rows, 29 distinct ids
    with pytest.raises(SystemExit, match="duplicate task_ids"):
        _verify(tmp_path, rows)


def test_verify_rejects_a_decode_change(tmp_path):
    rows = _screen_rows()
    for r in rows:
        r["decode"] = {"do_sample": True, "gen_max_new_tokens": 1024}
    with pytest.raises(SystemExit, match="DECODE DRIFT"):
        _verify(tmp_path, rows)


def test_verify_rejects_a_truncated_max_new_tokens(tmp_path):
    rows = _screen_rows()
    rows[0]["decode"] = {"do_sample": False, "gen_max_new_tokens": 512}
    with pytest.raises(SystemExit, match="DECODE DRIFT"):
        _verify(tmp_path, rows)


def test_verify_refuses_a_missing_screen_file(tmp_path):
    with pytest.raises(SystemExit, match="screen file not found"):
        S.verify_screen(tmp_path / "nope.jsonl", meta_path=tmp_path / "absent.json")


# ---------------------------------------------------------------- B. identity computation
def test_identity_all_identical():
    ident = S.screen_identity(_screen_rows())
    assert ident["identical_count"] == P.SCREEN_N == ident["n_screen"]
    assert ident["identity_rate"] == 1.0
    assert ident["divergent_task_ids"] == []
    assert all(t["sha_screen"] == t["sha_leg_a"] for t in ident["per_task"])


def test_identity_reports_offset_and_excerpts_for_a_divergence():
    rows = _screen_rows()
    ref = rows[4]["completion"]
    rows[4]["completion"] = ref[:50] + "§" + ref[51:]
    ident = S.screen_identity(rows)
    assert ident["identical_count"] == P.SCREEN_N - 1
    assert ident["divergent_task_ids"] == [rows[4]["id"]]
    bad = next(t for t in ident["per_task"] if not t["identical"])
    assert bad["first_diff_offset"] == 50
    assert bad["excerpt_screen"].startswith("§")
    assert bad["excerpt_screen"] != bad["excerpt_leg_a"]
    assert len(bad["excerpt_screen"]) <= S.EXCERPT_CHARS
    assert bad["sha_screen"] != bad["sha_leg_a"]


def test_first_diff_handles_a_pure_prefix():
    assert S.first_diff("abc", "abcdef") == 3
    assert S.first_diff("abc", "abc") == 3
    assert S.first_diff("xbc", "abc") == 0


# ---------------------------------------------------------------- C. grade cross-check fires
def _grade_file(tmp_path, name, passes):
    p = tmp_path / name
    p.write_text(json.dumps({"splits": {"public": {
        "problems": [{"id": i, "functional_pass": v} for i, v in passes.items()]}}}),
        encoding="utf-8")
    return p


def test_cross_check_passes_when_identical_tasks_grade_the_same(tmp_path):
    ident = S.screen_identity(_screen_rows(5))
    ids = [t["id"] for t in ident["per_task"]]
    same = {i: (n % 2 == 0) for n, i in enumerate(ids)}
    out = S.cross_check_grades(ident, _grade_file(tmp_path, "screen.json", same),
                               _grade_file(tmp_path, "lega.json", same))
    assert out["grader_deterministic"] is True and out["identical_tasks_checked"] == 5


def test_cross_check_fires_on_identical_text_grading_differently(tmp_path):
    ident = S.screen_identity(_screen_rows(5))
    ids = [t["id"] for t in ident["per_task"]]
    a = {i: False for i in ids}
    b = dict(a, **{ids[2]: True})               # same bytes, different verdict
    with pytest.raises(SystemExit, match="GRADER NONDETERMINISM"):
        S.cross_check_grades(ident, _grade_file(tmp_path, "screen.json", b),
                             _grade_file(tmp_path, "lega.json", a))


def test_cross_check_ignores_divergent_tasks(tmp_path):
    """A DIVERGENT task MAY grade differently — different text, different outcome."""
    rows = _screen_rows(5)
    rows[1]["completion"] += " // drift"
    ident = S.screen_identity(rows)
    ids = [t["id"] for t in ident["per_task"]]
    a = {i: False for i in ids}
    b = dict(a, **{ids[1]: True})
    out = S.cross_check_grades(ident, _grade_file(tmp_path, "screen.json", b),
                               _grade_file(tmp_path, "lega.json", a))
    assert out["identical_tasks_checked"] == 4   # the divergent one is not cross-checked


# ---------------------------------------------------------------- D. the FROZEN selector, wired
def test_selector_30_of_30_selects_protocol_a():
    sel = S.apply_selector(30, 30)
    assert sel["label"] == P.DETERMINISTIC_4BIT
    assert sel["protocol"]["protocol"].startswith("(a)")
    assert sel["referent_form"] == "base@4bit 0.297 EXACT & FINAL"
    assert sel["blocker_state"] == "CLOSED"
    assert "candidate generation" in sel["next"]


def test_selector_29_of_30_selects_protocol_b():
    sel = S.apply_selector(29, 30)
    assert sel["label"] == P.NONDETERMINISTIC_4BIT
    assert sel["protocol"]["protocol"].startswith("(b)")
    assert "k=3" in sel["referent_form"] and "superseded" in sel["referent_form"]
    assert sel["blocker_state"].startswith("OPEN")
    assert "NO candidates" in sel["next"]


def test_selector_uses_the_frozen_classifier_not_a_copy():
    for i in (0, 15, 29, 30):
        assert S.apply_selector(i, 30)["label"] == P.classify_determinism(i, 30)


def test_both_branches_assert_thresholds_unchanged():
    for i in (29, 30):
        sel = S.apply_selector(i, 30)
        for pre_reg in ("p<0.05", "breaks<=2", "held drop<=1", "delta>=+0.20"):
            assert pre_reg in sel["thresholds_unchanged"], (i, pre_reg)
        assert "UNCHANGED" in sel["thresholds_unchanged"]
        assert "UNCHANGED" in sel["protocol"]["threshold"]


def test_selector_rejects_impossible_counts():
    for bad in ((31, 30), (-1, 30)):
        with pytest.raises(ValueError):
            S.apply_selector(*bad)


# ---------------------------------------------------------------- E. D-number consistency
def test_d59_entry_has_no_dangling_d58_self_reference():
    assert S.dangling_d58_refs() == []


def test_a_d58_self_reference_would_be_caught():
    fake = ("2026-08-03 | D59 - PRE-REGISTRATION AMENDMENT ... the amendment is recorded as D58 "
            "and applies to P1 for the remainder of the project.")
    assert S.dangling_d58_refs(fake)


def test_d59_entry_is_the_amendment():
    entry = S.d59_entry()
    assert "PRE-REGISTRATION AMENDMENT" in entry
    assert "recorded as D59" in entry


# ---------------------------------------------------------------- immutable shas (DoD #3)
def test_immutable_shas_unchanged():
    assert P.immutable_shas() == P.IMMUTABLE_SHAS


def test_pre_registration_freeze_holds():
    """WAS: `assert P.assert_no_r3_number() == []`. That expired when R3-2u ran the arm, by design.
    The durable claim is that the evaluator (scripts/r3_p1p4.py @ f2bbb10) and the contract
    (docs/specs/r3_arm_artifact_spec_v1.md @ 4ce8163) predate the rows — pinned by bytes (D67)."""
    assert P.frozen_drift() == [], f"freeze drifted: {P.frozen_drift()}"


def test_check_writes_nothing_and_is_green():
    watched = [P.BASELINE_PREDS, P.GRADE_A, P.R1C_GENS]
    before = {str(p): P._sha_file(p) for p in watched}
    assert S.main(["--check"]) == 0
    assert {str(p): P._sha_file(p) for p in watched} == before


def test_ingest_refuses_to_select_without_a_screen():
    """No screen on disk => no selection. The classifier must never run on absent input."""
    if S.SCREEN_PREDS.exists():
        pytest.skip("screen has been ingested; the absent-input path no longer applies")
    with pytest.raises(SystemExit, match="screen file not found"):
        S.main(["--ingest"])
    assert not S.SELECTED_OUT.exists()
