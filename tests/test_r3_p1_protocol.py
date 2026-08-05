"""R3-2o — offline tests for the P1 variance-aware PRE-REGISTRATION AMENDMENT (D59).

Synthetic fixtures + the real (immutable) artifacts; no GPU, no network, no verifier. Runs on the
host AND in the docker gate. The point of these tests is that the selector and both protocol
definitions are FROZEN before any screen data exists, and — since R3-2u landed the arm — that the
pre-registration artifacts still carry the BYTES they were frozen with (section D).
"""
import json

import pytest

from sft.eval import r3_p1_protocol as P


# ---------------------------------------------------------------- A. the FROZEN selector
def test_classify_deterministic_requires_full_identity():
    assert P.classify_determinism(30, 30) == P.DETERMINISTIC_4BIT
    assert P.classify_determinism(1, 1) == P.DETERMINISTIC_4BIT


def test_classify_any_divergence_is_nondeterministic():
    assert P.classify_determinism(29, 30) == P.NONDETERMINISTIC_4BIT   # ONE divergence is enough
    assert P.classify_determinism(0, 30) == P.NONDETERMINISTIC_4BIT


def test_classify_rejects_impossible_counts():
    for bad in ((31, 30), (-1, 30), (0, 0), (0, -5)):
        with pytest.raises(ValueError):
            P.classify_determinism(*bad)


def test_select_returns_the_matching_protocol_object():
    label_d, proto_d = P.select(30, 30)
    label_n, proto_n = P.select(29, 30)
    assert (label_d, label_n) == (P.DETERMINISTIC_4BIT, P.NONDETERMINISTIC_4BIT)
    assert proto_d is P.PROTOCOL[P.DETERMINISTIC_4BIT]
    assert proto_n is P.PROTOCOL[P.NONDETERMINISTIC_4BIT]
    assert proto_d["k_replicates"] == 1 and proto_n["k_replicates"] == 3
    assert "0.297" in proto_d["referent"]          # (a) keeps the exact referent
    assert "SD" in proto_n["referent"]             # (b) supersedes it with mean +- SD


# ---------------------------------------------------------------- thresholds UNCHANGED, both branches
def test_both_protocols_leave_every_threshold_unchanged():
    for label in P.LABELS:
        thr = P.PROTOCOL[label]["threshold"]
        assert "threshold" in thr.lower() and "UNCHANGED" in thr, label
        for pre_reg in ("p<0.05", "breaks<=2", "held drop<=1", "delta>=+0.20"):
            assert pre_reg in thr, f"{label} dropped {pre_reg}"


def test_decision_text_names_both_branches_with_thresholds_unchanged():
    txt = P.DECISION_TEXT
    assert P.DECISION_ID == "D59" and txt.startswith("D59")
    for label in P.LABELS:
        assert label in txt
    # "threshold ... UNCHANGED" must appear for BOTH branches, not once for the pair
    assert txt.count("THRESHOLD UNCHANGED") >= 2
    assert "greedy" in txt.lower() and "NOT sampling seeds" in txt   # the corrected lever
    assert "BRANCH F" in txt                                        # retired here
    assert "59/155" in txt and "50/155" in txt                      # the fp16 spread on record


def test_decision_supersedes_the_n_seeds_wording():
    assert "n>=3 seeds" in P.DECISION_TEXT and "SUPERSEDES" in P.DECISION_TEXT


# ---------------------------------------------------------------- Protocol (b) reduction rules
def test_majority_vote():
    assert P.majority_vote([True, True, False]) is True
    assert P.majority_vote([True, False, False]) is False
    assert P.majority_vote([False, False, False]) is False
    with pytest.raises(ValueError):
        P.majority_vote([True, False])        # even -> no majority
    with pytest.raises(ValueError):
        P.majority_vote([])


def test_genuine_discordant_needs_two_of_three_same_direction():
    # arm fixes it in 2 of 3 pairings -> +1
    assert P.genuine_discordant([True, True, False], [False, False, False]) == 1
    # arm breaks it in 2 of 3 -> -1
    assert P.genuine_discordant([False, False, True], [True, True, True]) == -1
    # a single flip is noise, not a pair
    assert P.genuine_discordant([True, False, False], [False, False, False]) == 0
    # flips BOTH ways, neither direction reaching 2 -> noise
    assert P.genuine_discordant([True, False, False], [False, True, False]) == 0
    # 2 fixes vs 1 break IS a genuine pair (same direction in >=2 of 3), direction = +1
    assert P.genuine_discordant([True, False, True], [False, True, False]) == 1
    # concordant throughout
    assert P.genuine_discordant([True, True, True], [True, True, True]) == 0
    with pytest.raises(ValueError):
        P.genuine_discordant([True, True], [True, True, True])


# ---------------------------------------------------------------- C. the screen comparator
def _screen_file(tmp_path, rows):
    p = tmp_path / "r3_screen_preds.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def _leg_a_public(n):
    rows = [r for r in P._read_jsonl(P.BASELINE_PREDS)
            if r.get("leg") == P.LEG_A and r["split"] == "public"]
    return rows[:n]


def test_screen_all_identical_selects_protocol_a(tmp_path):
    rows = [{"id": r["id"], "split": "public", "completion": r["completion"]}
            for r in _leg_a_public(30)]
    rep = P.screen_compare(_screen_file(tmp_path, rows))
    assert rep["n_screen"] == 30 and rep["identical"] == 30
    assert rep["label"] == P.DETERMINISTIC_4BIT
    assert rep["protocol"]["protocol"].startswith("(a)")
    assert all(t["sha_screen"] == t["sha_leg_a"] for t in rep["per_task"])


def test_screen_one_divergence_selects_protocol_b(tmp_path):
    rows = [{"id": r["id"], "split": "public", "completion": r["completion"]}
            for r in _leg_a_public(30)]
    rows[7]["completion"] += " // one byte of drift"
    rep = P.screen_compare(_screen_file(tmp_path, rows))
    assert rep["identical"] == 29 and rep["label"] == P.NONDETERMINISTIC_4BIT
    assert rep["protocol"]["protocol"].startswith("(b)")
    diverged = [t for t in rep["per_task"] if not t["identical"]]
    assert len(diverged) == 1 and diverged[0]["sha_screen"] != diverged[0]["sha_leg_a"]


def test_screen_refuses_a_task_with_no_leg_a_row(tmp_path):
    rows = [{"id": "not_a_public_task", "split": "public", "completion": "x"}]
    with pytest.raises(SystemExit, match="no matching leg-A public row"):
        P.screen_compare(_screen_file(tmp_path, rows))


def test_screen_compare_does_not_write_anything(tmp_path):
    """The comparator is pure; only the CLI writes. Referents stay byte-identical."""
    watched = [P.BASELINE_PREDS, P.GRADE_A, P.R1C_GENS]
    before = {str(p): P._sha_file(p) for p in watched}
    rows = [{"id": r["id"], "split": "public", "completion": r["completion"]}
            for r in _leg_a_public(5)]
    P.screen_compare(_screen_file(tmp_path, rows))
    assert {str(p): P._sha_file(p) for p in watched} == before


# ------------------------------------------------- D. the PRE-REGISTRATION FREEZE (was: no R3 number)
#
# WAS, R3-2o..R3-2t, while the arm was unrun:
#
#     def test_no_r3_arm_output_exists():
#         assert P.assert_no_r3_number() == []
#
#     def test_this_unit_created_no_preds_or_candidates():
#         stray = sorted(... glob r3_candidates*/r3_arm*/sft/runs/r3/*/grade_arm*)
#         assert stray == [], f"R3 arm/candidate artifacts present: {stray}"
#
# Both asserted the DATA WAS ABSENT. That is not the claim the paper makes, and it was guaranteed to
# expire the instant the arm ran (spec §1 says so in as many words). The claim is that the evaluator
# and the contract were frozen BEFORE the rows existed — so the guards now pin those BYTES, which
# stays true forever. Byte-level, hermetic, no git in the R0 image (D67, R3-2u).
def test_pre_registration_freeze_holds():
    """scripts/r3_p1p4.py @ f2bbb10 and the contract @ 4ce8163 are byte-identical to their freeze."""
    assert P.frozen_drift() == [], (
        "a pre-registration artifact drifted from its freeze commit: "
        f"{ {n: (P.FROZEN_SHAS[n], P.frozen_shas()[n]) for n in P.frozen_drift()} }")


def test_every_frozen_name_pins_its_freeze_commit():
    """The failure message must name WHICH freeze moved — a bare sha mismatch is not actionable."""
    assert set(P.FROZEN_SHAS) == set(P.FROZEN_PATHS)
    assert P.FROZEN_SHAS.keys() >= {"scripts/r3_p1p4.py@f2bbb10",
                                    "docs/specs/r3_arm_artifact_spec_v1.md@4ce8163"}
    for name, path in P.FROZEN_PATHS.items():
        assert name.split("@")[0] == path.relative_to(P.ROOT).as_posix()
        assert len(name.split("@")[1]) >= 7, f"{name} does not name a freeze commit"


def test_freeze_guard_fires_on_a_mutated_byte(tmp_path, monkeypatch):
    """NEGATIVE CONTROL. A guard nobody has seen fail is a guard nobody knows works — and this one
    replaced a check that DID fail loudly, so it owes us a demonstration."""
    victim = tmp_path / "r3_p1p4.py"
    victim.write_text(P.FROZEN_PATHS["scripts/r3_p1p4.py@f2bbb10"].read_text(encoding="utf-8")
                      + "# one appended byte\n", encoding="utf-8")
    monkeypatch.setitem(P.FROZEN_PATHS, "scripts/r3_p1p4.py@f2bbb10", victim)
    assert P.frozen_drift() == ["scripts/r3_p1p4.py@f2bbb10"]
    with pytest.raises(SystemExit, match="PRE-REGISTRATION FREEZE BROKEN"):
        P.main(["--check"])


def test_arm_outputs_are_now_expected_to_exist():
    """The other half of the flip, kept explicit: assert_no_r3_number() still WORKS, it just no
    longer has to be empty. Left readable so nobody re-adds the expired assertion by reflex."""
    assert isinstance(P.assert_no_r3_number(), list)


# ---------------------------------------------------------------- immutable shas (DoD #3)
def test_immutable_shas_unchanged():
    now = P.immutable_shas()
    assert now == P.IMMUTABLE_SHAS


def test_baseline_preds_is_352_rows_and_matches_provenance():
    rows = P._read_jsonl(P.BASELINE_PREDS)
    assert len(rows) == P.BASELINE_ROWS
    prov = json.loads(P.PROVENANCE.read_text(encoding="utf-8"))
    assert P.immutable_shas()["r3_baseline_preds_352"] == prov["staged_sha256"]


def test_check_is_green_and_writes_nothing():
    watched = [P.BASELINE_PREDS, P.GRADE_A, P.R1C_GENS]
    before = {str(p): P._sha_file(p) for p in watched}
    assert P.main(["--check"]) == 0
    assert {str(p): P._sha_file(p) for p in watched} == before
