"""Synthetic-fixture tests for the R2f pre-registered verdict (sft.eval.r2f_verdict).

Each scenario isolates ONE of W1-W4 so a rule change can't pass silently. The target
set is injected (5 synthetic sequential both_fail ids) so these never touch the real
frozen set. Public layout is fixed: 5 targets (baseline fails all — they are
both_fail) + 5 non-sequential N1..N5 (baseline passes N1..N3).
"""
from sft.eval.r2f_verdict import verdict

TARGETS = ["T1", "T2", "T3", "T4", "T5"]


def P(pid, ok, seq=False, ab=False):
    ok = bool(ok) and not ab
    return {
        "id": pid, "functional_pass": ok, "abstained": bool(ab),
        "sequential": seq, "synth_clean": ok, "timed_out": False,
        "signals": {"compiles": ok, "simulates": ok, "tests_passed": ok,
                    "synthesizes": ok, "latches_inferred": False},
    }


def grade(public, held=None, probe=None):
    splits = {"public": {"problems": public}}
    if held is not None:
        splits["held"] = {"problems": held}
    if probe is not None:
        splits["probe"] = {"problems": probe}
    return {"splits": splits}


def base_public():
    # baseline fails every target (both_fail) and passes N1..N3 (3/10 = 0.30).
    return [P(t, False, seq=True) for t in TARGETS] + \
           [P(f"N{i}", i <= 3, seq=False) for i in range(1, 6)]


def held(n_pass=12):
    return [P(f"H{i}", i <= n_pass, seq=True) for i in range(1, 13)]


def _run(base_pub, r2f_pub, base_held=None, r2f_held=None):
    return verdict(grade(base_pub, base_held), grade(r2f_pub, r2f_held), target_ids=TARGETS)


# --- W1 --------------------------------------------------------------------

def test_tie_fails_w1():
    """r2f == baseline: pass@1 not strictly greater -> W1 fails -> overall FAIL."""
    res = _run(base_public(), base_public(), held(12), held(12))
    assert res["W1_public_beats_baseline"]["ok"] is False
    assert res["pass"] is False


def test_regression_fails_w1():
    """r2f drops a problem the baseline passed -> pass@1 falls -> W1 fails."""
    r2f = [P(t, False, seq=True) for t in TARGETS] + \
          [P("N1", False, seq=False)] + [P(f"N{i}", i <= 3, seq=False) for i in range(2, 6)]
    res = _run(base_public(), r2f, held(12), held(12))
    assert res["W1_public_beats_baseline"]["ok"] is False
    assert res["pass"] is False


# --- W2 --------------------------------------------------------------------

def test_clean_win_passes():
    """Gains land on the target set (net_target_gain=3 = all of net_public_gain=3)."""
    r2f = [P(t, t in {"T1", "T2", "T3"}, seq=True) for t in TARGETS] + \
          [P(f"N{i}", i <= 3, seq=False) for i in range(1, 6)]
    res = _run(base_public(), r2f, held(12), held(12))
    assert all(res[k]["ok"] for k in
               ("W1_public_beats_baseline", "W2_localization",
                "W3_heldout_regression_guard", "W4_no_catastrophic_forgetting"))
    assert res["pass"] is True
    assert res["W2_localization"]["net_target_gain"] == 3


def test_win_that_does_not_localize_fails():
    """Public pass@1 rises (W1 ok) but the majority of the gain is OFF-target -> W2 FAIL."""
    # +1 on target (T1), +2 off-target (N4,N5): net_public_gain=3, net_target_gain=1.
    r2f = [P("T1", True, seq=True)] + [P(t, False, seq=True) for t in TARGETS[1:]] + \
          [P(f"N{i}", True, seq=False) for i in range(1, 6)]
    res = _run(base_public(), r2f, held(12), held(12))
    assert res["W1_public_beats_baseline"]["ok"] is True
    assert res["W2_localization"]["ok"] is False
    assert res["pass"] is False


# --- W3 --------------------------------------------------------------------

def _clean_win_r2f():
    return [P(t, t in {"T1", "T2", "T3"}, seq=True) for t in TARGETS] + \
           [P(f"N{i}", i <= 3, seq=False) for i in range(1, 6)]


def test_heldout_drop_of_one_passes():
    """Held-out regresses by exactly 1 (<=1) -> W3 ok; the winning arm still PASSES."""
    res = _run(base_public(), _clean_win_r2f(), held(12), held(11))
    assert res["W3_heldout_regression_guard"]["held_drop"] == 1
    assert res["W3_heldout_regression_guard"]["ok"] is True
    assert res["pass"] is True


def test_heldout_drop_of_three_fails():
    """Held-out regresses by 3 (>1) -> W3 fails even though W1/W2/W4 pass."""
    res = _run(base_public(), _clean_win_r2f(), held(12), held(9))
    assert res["W3_heldout_regression_guard"]["held_drop"] == 3
    assert res["W3_heldout_regression_guard"]["ok"] is False
    assert res["pass"] is False


# --- W4 --------------------------------------------------------------------

def test_catastrophic_forgetting_fails_w4():
    """Non-sequential subset regresses by 3 (>2) -> W4 fails."""
    # r2f wins on targets (+3) but destroys N1..N3 (non-seq, -3).
    r2f = [P(t, t in {"T1", "T2", "T3"}, seq=True) for t in TARGETS] + \
          [P(f"N{i}", False, seq=False) for i in range(1, 6)]
    res = _run(base_public(), r2f, held(12), held(12))
    assert res["W4_no_catastrophic_forgetting"]["nonseq_regression"] == 3
    assert res["W4_no_catastrophic_forgetting"]["ok"] is False
    assert res["pass"] is False


# --- template-memorization diagnostic --------------------------------------

def test_template_memorization_delta_reported():
    probe = [P(f"PR{i}", True, seq=True) for i in range(1, 11)]  # probe pass@1 = 1.0
    res = verdict(grade(base_public()), grade(_clean_win_r2f(), probe=probe),
                  target_ids=TARGETS)
    tm = res["template_memorization"]
    assert tm["probe_pass_at_1"] == 1.0
    assert tm["delta"] == round(1.0 - res["W1_public_beats_baseline"]["r2f_pass_at_1"], 4)
