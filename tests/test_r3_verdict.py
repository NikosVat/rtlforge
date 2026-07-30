"""R3 STEP 4 — the PRE-REGISTERED stop rule behaves as frozen, on SYNTHETIC fixtures.

No real R3 number exists; these hand-built grades exercise each pre-registered branch:
clean win (PASS); a win with p~0.4 (FAIL P1 — a bare threshold is not evidence); a win
with 3 base-passing breaks (FAIL P2); held-out drops of 1 (pass) and 3 (fail P3); a probe
delta of +0.30 (PASS with a P4 FLAG, not a fail). Part of the docker unit gate.
"""
from sft.eval import r3_verdict as V


def _prob(pid, passed):
    return {"id": pid, "functional_pass": bool(passed), "abstained": False,
            "signals": {}, "sequential": False, "category": "x"}


def _split(n_pass, n_total, prefix):
    return [_prob(f"{prefix}{i}", i < n_pass) for i in range(n_total)]


def _grade(public, held=None, probe=None):
    s = {"public": {"problems": public}}
    if held is not None:
        s["held"] = {"problems": held}
    if probe is not None:
        s["probe"] = {"problems": probe}
    return {"splits": s}


def _paired_public(n, base_pass_ids, r3_pass_ids):
    base = [_prob(f"p{i}", i in base_pass_ids) for i in range(n)]
    r3 = [_prob(f"p{i}", i in r3_pass_ids) for i in range(n)]
    return base, r3


HELD12 = [_prob(f"h{i}", True) for i in range(12)]   # base held saturated (12/12)


def test_clean_win_passes():
    # base passes p0..p7 (8/20); R3 passes p0..p14 (15/20): b=7 fixed, c=0 broken -> p=0.0156.
    base, r3 = _paired_public(20, set(range(8)), set(range(15)))
    res = V.verdict(_grade(base, HELD12), _grade(r3, HELD12))
    assert res["pass"] is True
    p1 = res["P1_public_beats_baseline_significantly"]
    assert p1["ok"] and p1["mcnemar_p_two_sided"] < 0.05 and p1["r3_pass_at_1"] > 0.381


def test_win_with_insignificant_p_fails_P1():
    # b=4, c=1 -> McNemar exact two-sided = 0.375; R3 pass@1 = 11/20 = 0.55 > 0.381.
    base, r3 = _paired_public(20, set(range(8)), set(range(1, 12)))  # break p0, keep 1..7, add 8..11
    res = V.verdict(_grade(base, HELD12), _grade(r3, HELD12))
    p1 = res["P1_public_beats_baseline_significantly"]
    assert p1["mcnemar_b_fixed"] == 4 and p1["mcnemar_c_broken"] == 1
    assert abs(p1["mcnemar_p_two_sided"] - 0.375) < 1e-9
    assert p1["ok"] is False and res["pass"] is False   # beat the bar, not the significance


def test_three_base_breaks_fails_P2():
    # c=3 base-passing breaks (P2 max 2) even though the win is highly significant (b=15).
    base, r3 = _paired_public(30, set(range(10)), set(range(3, 25)))  # break p0,p1,p2; add 10..24
    res = V.verdict(_grade(base, HELD12), _grade(r3, HELD12))
    assert res["P1_public_beats_baseline_significantly"]["ok"] is True
    p2 = res["P2_non_target_regression"]
    assert p2["base_passing_broken"] == 3 and p2["ok"] is False
    assert res["pass"] is False


def test_heldout_drop_one_passes_three_fails():
    base, r3 = _paired_public(20, set(range(8)), set(range(15)))   # clean public win
    held_r3_drop1 = [_prob(f"h{i}", i < 11) for i in range(12)]    # 11/12: drop 1
    held_r3_drop3 = [_prob(f"h{i}", i < 9) for i in range(12)]     # 9/12: drop 3
    ok = V.verdict(_grade(base, HELD12), _grade(r3, held_r3_drop1))
    bad = V.verdict(_grade(base, HELD12), _grade(r3, held_r3_drop3))
    assert ok["P3_heldout_regression_guard"]["held_drop"] == 1 and ok["pass"] is True
    assert bad["P3_heldout_regression_guard"]["held_drop"] == 3
    assert bad["P3_heldout_regression_guard"]["ok"] is False and bad["pass"] is False


def test_probe_memo_delta_flags_but_still_passes():
    base, r3 = _paired_public(20, set(range(8)), set(range(14)))   # R3 pass@1 = 14/20 = 0.70; b=6,c=0 (sig)
    probe = _split(10, 10, "probe")                                # probe pass@1 = 1.00 -> delta +0.30
    res = V.verdict(_grade(base, HELD12), _grade(r3, held=HELD12, probe=probe),
                    templated_seq_share=0.35)
    p4 = res["P4_memorization_diagnostic"]
    assert abs(p4["delta"] - 0.30) < 1e-9 and p4["flag"] is True
    assert p4["templated_seq_pair_share"] == 0.35
    assert res["pass"] is True    # P4 FLAGS, it does not fail
