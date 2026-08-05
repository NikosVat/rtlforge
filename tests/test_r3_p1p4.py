"""R3-2t — the FROZEN P1-P4 evaluator (scripts/r3_p1p4.py), tested BEFORE any arm data exists.

Three layers:
  1. the McNemar primitive, against HAND-COMPUTED values (not against another implementation);
  2. each of the four thresholds, at the boundary and one step either side;
  3. the preflight — the committed synthetic 197-row fixture end to end, plus the stripped
     negative control that must be REFUSED.

scripts/ is not a package, so load by path (same idiom as tests/test_report_back.py).
"""
import importlib.util
import json
from pathlib import Path

import pytest

from sft.eval import r3_p1_protocol as P
from sft.eval import r3_verdict as V
from sft.eval.r2f_stats import mcnemar_exact

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("r3_p1p4", ROOT / "scripts" / "r3_p1p4.py")
r3_p1p4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r3_p1p4)

FIX = ROOT / "tests" / "fixtures" / "r3_arm"
ARM_PREDS, ARM_NOSTAMP = FIX / "arm_preds.jsonl", FIX / "arm_preds.nostamp.jsonl"
ARM_GRADE = FIX / "arm_grade.json"


# ---------------------------------------------------------------- 1. the McNemar primitive
def test_hand_computed_b9_c1():
    """n=10, min(b,c)=1 -> tail = (C(10,0)+C(10,1))/2^10 = 11/1024; p = 2*tail = 0.021484375."""
    assert mcnemar_exact(9, 1)["p_two_sided"] == 0.021484375


def test_no_discordant_pairs_is_p_one():
    assert mcnemar_exact(0, 0)["p_two_sided"] == 1.0
    assert mcnemar_exact(0, 0)["n_discordant"] == 0


def test_p_is_symmetric_and_capped_at_one():
    assert mcnemar_exact(1, 9)["p_two_sided"] == mcnemar_exact(9, 1)["p_two_sided"]
    assert mcnemar_exact(5, 5)["p_two_sided"] == 1.0


# ---------------------------------------------------------------- grade builders (synthetic)
def _split(prefix, passes, n):
    return {"problems": [{"id": f"{prefix}{i}", "split": prefix, "abstained": False,
                          "functional_pass": i < passes} for i in range(n)]}


def _grade(*, pub, pub_n, held, held_n=12, probe=0, probe_n=30):
    return {"config_check": {"match": True},
            "splits": {"public": _split("pub", pub, pub_n), "held": _split("held", held, held_n),
                       "probe": _split("probe", probe, probe_n)}}


def _arm_public(base_n, base_pass, *, b, c):
    """An arm public split with exactly `b` base-fails fixed and `c` base-passes broken."""
    problems = []
    fixed = broken = 0
    for i in range(base_n):
        was = i < base_pass
        now = was
        if was and broken < c:
            now, broken = False, broken + 1
        elif not was and fixed < b:
            now, fixed = True, fixed + 1
        problems.append({"id": f"pub{i}", "split": "public", "abstained": False,
                         "functional_pass": now})
    assert (fixed, broken) == (b, c), (fixed, broken)
    return {"problems": problems}


def _pair(*, b, c, base_pub=46, pub_n=155, base_held=6, arm_held=6, probe=0, probe_n=30):
    base = _grade(pub=base_pub, pub_n=pub_n, held=base_held)
    arm = _grade(pub=base_pub, pub_n=pub_n, held=arm_held, probe=probe, probe_n=probe_n)
    arm["splits"]["public"] = _arm_public(pub_n, base_pub, b=b, c=c)
    return base, arm


# ---------------------------------------------------------------- 2. the four thresholds
@pytest.mark.parametrize("b, c, expect_ok", [
    (6, 0, True),     # p = 2 * 1/2^6 = 0.03125  <  0.05 -> ok
    (5, 0, False),    # p = 2 * 1/2^5 = 0.0625   >= 0.05 -> not ok
])
def test_P1_boundary_either_side_of_alpha(b, c, expect_ok):
    base, arm = _pair(b=b, c=c)
    p1 = V.verdict(base, arm)["P1_public_beats_baseline_significantly"]
    assert (p1["mcnemar_p_two_sided"] < V.P1_ALPHA) is expect_ok
    assert p1["ok"] is expect_ok


def test_P1_requires_beating_the_bar_not_just_significance():
    """A SIGNIFICANT loss is still a loss: p<0.05 with c>b must not pass P1."""
    base, arm = _pair(b=0, c=6)
    p1 = V.verdict(base, arm)["P1_public_beats_baseline_significantly"]
    assert p1["mcnemar_p_two_sided"] < V.P1_ALPHA and p1["ok"] is False


@pytest.mark.parametrize("c, expect_ok", [(2, True), (3, False)])
def test_P2_boundary_at_two_breaks(c, expect_ok):
    """A 'break' is a public problem the BASE passes and the arm does not (r3_verdict._paired_bc)."""
    base, arm = _pair(b=9, c=c)
    p2 = V.verdict(base, arm)["P2_non_target_regression"]
    assert p2["base_passing_broken"] == c
    assert p2["max_allowed"] == V.P2_MAX_BASE_BREAKS == 2
    assert p2["ok"] is expect_ok


@pytest.mark.parametrize("arm_held, drop, expect_ok", [(5, 1, True), (4, 2, False)])
def test_P3_boundary_at_a_one_problem_held_drop(arm_held, drop, expect_ok):
    base, arm = _pair(b=9, c=1, base_held=6, arm_held=arm_held)
    p3 = V.verdict(base, arm)["P3_heldout_regression_guard"]
    assert p3["held_drop"] == drop and p3["max_allowed"] == V.P3_MAX_HELD_DROP == 1
    assert p3["ok"] is expect_ok


@pytest.mark.parametrize("probe, probe_n, expect_flag", [
    (11, 20, True),     # probe 0.55 - public 0.35 = 0.20 exactly -> FLAGS (the rule is >=)
    (10, 20, False),    # probe 0.50 - public 0.35 = 0.15         -> no flag
])
def test_P4_boundary_at_the_memorization_delta(probe, probe_n, expect_flag):
    # pub_n=100 with 27 base passes, +9 fixed -1 broken = 35/100, so the delta is exact.
    base, arm = _pair(b=9, c=1, base_pub=27, pub_n=100, probe=probe, probe_n=probe_n)
    p4 = V.verdict(base, arm)["P4_memorization_diagnostic"]
    assert p4["public_pass_at_1"] == 0.35
    assert p4["delta"] == round(probe / probe_n - 0.35, 4)
    assert p4["flag_threshold"] == V.P4_MEMO_FLAG_DELTA == 0.20
    assert p4["flag"] is expect_flag


def test_P4_flags_but_never_gates():
    base, arm = _pair(b=9, c=1, base_pub=27, pub_n=100, probe=11, probe_n=20)
    res = V.verdict(base, arm)
    assert res["P4_memorization_diagnostic"]["flag"] is True
    assert res["pass"] is True                      # P4 is a diagnostic, not a gate
    assert res["decision_rule"].startswith("PASS = P1 AND P2 AND P3")


# ---------------------------------------------------------------- 3. the base-referent guard
def test_base_numbers_are_read_from_the_artifact_not_hardcoded():
    base = V.load_grade(ROOT / "sft/runs/r3_baseline/grade_base_4bit.json")
    assert r3_p1p4.base_counts(base) == {"public": (46, 155), "held": (6, 12), "probe": (8, 30)}
    assert r3_p1p4.assert_base_referent(base)["public"] == {"pass": 46, "n": 155}


def test_base_mismatch_is_a_hard_fail():
    moved = _grade(pub=47, pub_n=155, held=6, probe=8, probe_n=30)   # 47/155, not 46/155
    with pytest.raises(SystemExit) as exc:
        r3_p1p4.assert_base_referent(moved)
    assert "BASE REFERENT MISMATCH" in str(exc.value) and "EXACT & FINAL" in str(exc.value)


# ---------------------------------------------------------------- 4. preflight (no GPU)
def test_synthetic_fixture_ingests_and_grades_end_to_end(tmp_path):
    res = r3_p1p4.evaluate(ARM_PREDS, ARM_GRADE, require_protocol=False)
    assert res["arm_ingest"]["n"] == 197
    assert res["arm_ingest"]["split_counts"] == {"public": 155, "held": 12, "probe": 30}
    assert res["arm_ingest"]["same_set"] is True and res["arm_ingest"]["same_order"] is True
    assert res["arm_grade_shape"]["n_graded"] == 197
    assert res["base_referent_read"]["public"] == {"pass": 46, "n": 155}
    # the fixture is built at b=9, c=1 -> the hand-computed p
    p1 = res["P1_public_beats_baseline_significantly"]
    assert (p1["mcnemar_b_fixed"], p1["mcnemar_c_broken"]) == (9, 1)
    assert p1["mcnemar_p_two_sided"] == round(0.021484375, 4)
    out = tmp_path / "r3_p1p4.json"
    out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert json.loads(out.read_text(encoding="utf-8"))["pass"] is True


def test_stripped_negative_control_is_refused_as_schema_insufficient():
    with pytest.raises(SystemExit) as exc:
        r3_p1p4.ingest_arm(ARM_NOSTAMP)
    msg = str(exc.value)
    assert r3_p1p4.SCHEMA_INSUFFICIENT in msg
    assert "kernel_script" in msg and "run_id" in msg and "run_started_utc" in msg
    assert "no partial grade, no repair" in msg


def test_negative_control_differs_from_the_good_fixture_ONLY_by_the_stamp():
    """Otherwise the control would prove nothing: it must fail for the stamp and nothing else."""
    good, bad = P._read_jsonl(ARM_PREDS), P._read_jsonl(ARM_NOSTAMP)
    stamp = set(r3_p1p4.ROW_KEYS) - {"completion", "id", "leg", "load_config", "split"}
    assert stamp == {"run_id", "run_started_utc", "kernel_script"}
    assert [{k: v for k, v in r.items() if k not in stamp} for r in good] == bad


@pytest.mark.parametrize("mutate, expect", [
    (lambda rs: rs[:-1], "id SET"),          # a dropped row fails on the id set, which runs first
    # ids and order intact, split LABELS moved -> the counts clause is what must fire
    (lambda rs: [dict(r, split="probe") if r["split"] == "held" else r for r in rs],
     "split counts"),
    (lambda rs: [dict(r, run_id="other") if i else r for i, r in enumerate(rs)], "run_ids"),
    (lambda rs: [dict(r, leg="A_4bit_nf4") for r in rs], "leg label"),
    (lambda rs: [dict(r, extra=1) for r in rs], "row key set"),
    (lambda rs: rs[1:2] + rs[0:1] + rs[2:], "id ORDER"),
])
def test_each_contract_clause_refuses(tmp_path, mutate, expect):
    rows = mutate(P._read_jsonl(ARM_PREDS))
    p = tmp_path / "arm.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        r3_p1p4.ingest_arm(p)
    assert expect in str(exc.value) and r3_p1p4.SCHEMA_INSUFFICIENT in str(exc.value)


def test_load_parity_is_read_from_the_preds_not_the_grade():
    """R3-2t finding: grade_base_4bit.json records NO load_config, so parity must come from the
    rows, where the config was derived from the loaded model."""
    base = V.load_grade(ROOT / "sft/runs/r3_baseline/grade_base_4bit.json")
    assert V.load_config_of(base) is None            # the reason the grade cannot answer it
    ing = r3_p1p4.ingest_arm(ARM_PREDS)
    assert ing["load_config"] == ing["leg_a_load_config"]
    assert ing["load_config"]["load_in_4bit"] is True
    assert ing["load_config"]["double_quant"] is False


# ---------------------------------------------------------------- 5. optional host cross-check
def test_mcnemar_matches_scipy_when_scipy_is_present():
    """OPTIONAL, and deliberately carries NO marker.

    The host-only marker means "needs a dep the R0 image lacks, and MUST be green on host"
    (pyproject). scipy is not installed on the host either, so that marker's own contract would be
    false here, and it would add a 7th deselection to a gate whose skip set is meant to be exactly
    the six enumerable environmental ones. importorskip already makes this optional in BOTH
    environments, which is all the cross-check needs."""
    scipy_stats = pytest.importorskip("scipy.stats")
    for b, c in [(9, 1), (0, 0), (6, 0), (5, 0), (3, 7), (12, 12)]:
        want = scipy_stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
        assert mcnemar_exact(b, c)["p_two_sided"] == pytest.approx(want, rel=1e-12)
