"""R3-3o — the preference-training / P1-P4-arm PRE-REGISTRATION, tested (D103, D104).

Pure Python: no GPU, no network, no verifier, no subprocess, no git. Runs on the host AND in the
hermetic R0 image, and adds ZERO skips — the R0 image has no git (D62), so nothing here shells out.

What these assert is not that the contract is *good*. It is that the contract is FIXED and that
every number in it still agrees with the world it was derived from: the pair sha, the admission,
the disjointness, the four thresholds ast-read out of the stop rule, the forbidden list, and the
two refusals (the preflight without D103, the smoke on a real path).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import r3_train_preflight as TP  # noqa: E402
from sft.eval import r3_p1_protocol as P  # noqa: E402

# The contract's text sha as a LITERAL. It is the same string the registry pins; spelling it here
# too means an edit to the contract must be an edit in three places or it goes red.
CONTRACT_TEXT_SHA256 = "d7b48c46e1da439d59ea52b4c0e77a764546a0b8151adb87058da37ef9dbac38"
CONTRACT_KEY = "docs/specs/r3_train_contract_01.json@R3-3o"

# The admitted pair set, by BYTES. R3-3k's number, re-spelled here so a rebuilt pair set cannot
# quietly become this contract's input.
PAIRS_SHA256 = "6fb32f3720e60274758f24b352f0000c5e1b2820f2e344c18fe5311e5e13294c"

PREREG_THRESHOLDS = {"P1_ALPHA": 0.05, "P2_MAX_BASE_BREAKS": 2,
                     "P3_MAX_HELD_DROP": 1, "P4_MEMO_FLAG_DELTA": 0.20}


@pytest.fixture(scope="module")
def contract() -> dict:
    return json.loads(TP.CONTRACT.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- A. the freeze
def test_contract_text_sha_is_the_literal():
    assert TP._sha_text(TP.CONTRACT) == CONTRACT_TEXT_SHA256


def test_contract_is_in_the_p1p4_registry_and_holds_its_bytes():
    """Pinned in the SAME commit that created it, BEFORE it had a consumer — the R3-2s/2t ordering
    (D66/D67) applied to the training recipe."""
    assert P.FROZEN_SHAS[CONTRACT_KEY] == CONTRACT_TEXT_SHA256
    assert P.FROZEN_PATHS[CONTRACT_KEY] == TP.CONTRACT
    assert P.frozen_drift() == [], "a pre-registration artifact drifted from its freeze"


def test_the_addition_moved_nothing_and_the_candidate_registry_is_untouched():
    """ADDITION, not re-pin. The candidate registry is a different family and stays at ELEVEN."""
    import r3_cand_protocol as C

    assert len(P.FROZEN_SHAS) == 6
    assert len(C.FROZEN_SHAS) == 11
    assert CONTRACT_KEY not in C.FROZEN_SHAS, "the contract belongs to ONE registry, not both"


# ---------------------------------------------------------------- B. the thresholds
def test_thresholds_agree_across_all_three_spellings():
    """ast-read out of sft/eval/r3_verdict.py == the contract == the four pre-registered values.
    A mismatch stops the unit; it is NOT reconciled by editing either side."""
    assert TP.read_verdict_thresholds() == PREREG_THRESHOLDS
    assert TP.PREREG_THRESHOLDS == PREREG_THRESHOLDS


def test_contract_carries_the_same_thresholds(contract):
    assert contract["derived"]["verdict"]["thresholds"] == PREREG_THRESHOLDS
    assert contract["derived"]["verdict"]["thresholds_read_by"] == "ast, NO FALLBACK"


def test_threshold_reader_has_no_fallback(tmp_path, monkeypatch):
    """NEGATIVE CONTROL. A reader that quietly returns the pre-registered value when the module does
    not declare it would make the contract agree with ITSELF rather than with the code."""
    victim = tmp_path / "r3_verdict.py"
    victim.write_text("P1_ALPHA = 0.05\n", encoding="utf-8")
    monkeypatch.setattr(TP, "VERDICT_MODULE", victim)
    with pytest.raises(SystemExit, match="does not declare"):
        TP.read_verdict_thresholds()


# ---------------------------------------------------------------- C. the inputs
def test_pairs_sha_and_admission(contract):
    inp = contract["derived"]["inputs"]
    assert inp["pairs"]["sha256"] == PAIRS_SHA256
    assert inp["pairs"]["n_pairs"] == 183
    assert inp["pairs"]["n_problems"] == 67
    assert inp["pairs"]["source_counts"] == {"original": 119, "templated_seq": 64}
    assert inp["yield_result"]["admitted"] is True
    assert "NOT re-applied" in inp["yield_result"]["handling"]


def test_disjointness_is_zero_and_hard(contract):
    """This is what makes P1-P4 mean anything."""
    d = contract["derived"]["disjointness"]
    assert d["intersection_n"] == 0
    assert d["training_problem_ids_n"] == 67
    assert d["leg_a_ids_n"] == 197
    assert "HARD FAIL" in d["rule"] and "no warning path" in d["rule"]


def test_load_config_is_the_one_source(contract):
    from sft.r3_config import R3_ARM_LOAD_CONFIG

    lc = contract["derived"]["load_config"]
    assert lc["config"] == dict(R3_ARM_LOAD_CONFIG)
    assert lc["config"]["double_quant"] is False
    assert "VOID" in lc["void_rule"]


def test_engagement_is_imported_not_respelled(contract):
    import r3_cand_ingest as ING

    e = contract["derived"]["engagement"]
    assert e["min_distinct"] == ING.CR.ENGAGE_MIN_DISTINCT
    assert e["min_frac"] == ING.CR.ENGAGE_MIN_FRAC


def test_leg_a_family_composition(contract):
    """D102's counts, re-derived from the ids by R3-3n's rule. fsm and shift are present in EVAL and
    absent from the training input — the declared limitation, in numbers."""
    fams = contract["derived"]["families"]
    assert fams["leg_a"] == {"counters": 5, "edge": 7, "fsm": 14, "non_sequential": 167, "shift": 4}
    assert fams["leg_a_total"] == 197
    train = fams["training_problems"]
    assert train.get("fsm", 0) == 0 and train.get("shift", 0) == 0
    assert sum(train.values()) == 67


def test_referent_is_asserted_by_sha_and_never_re_measured(contract):
    r = contract["derived"]["verdict"]["referent"]
    assert r["sha256"] == TP.GRADE_BASE_SHA256
    assert r["counts"] == {"public": [46, 155], "held": [6, 12], "probe": [8, 30]}
    assert "never re-measured" in r["status"]


# ---------------------------------------------------------------- D. the recipe
def test_the_recipe_is_fixed_and_not_a_tuning_surface(contract):
    t = contract["training"]
    assert t["objective"] == "DPO" and t["loss"] == "sigmoid" and t["beta"] == 0.1
    assert t["epochs"] == 2 and t["epochs_fixed"] is True
    assert t["early_stopping"] is False
    assert t["checkpoint_selection"] == "final, no selection"
    assert t["n_runs"] == 1
    assert t["adapter"] == {"kind": "LoRA", "r": 16, "alpha": 32, "dropout": 0.05,
                            "targets": "the attention + MLP projections"}
    assert t["reference_model"]["separate_reference_weights"] is False
    assert t["precision"]["compute"] == "fp16" and t["precision"]["bf16"] is False
    assert "Turing" in t["precision"]["reason"]


def test_the_dpo_library_is_a_field_not_a_memory(contract):
    lib = contract["training"]["library"]
    assert lib["name"] is None and lib["version"] is None
    assert lib["pinned_from_memory"] is False
    assert "R3-3p" in lib["filled_by"] and "INTROSPECTION" in lib["assertion_owed"]


def test_the_arm_is_d71s_arm_and_not_the_positive_controls_bytes(contract):
    a = contract["arm"]
    assert a["decode"] == {"do_sample": False, "max_new_tokens": 1024, "k": 1}
    assert a["rows_expected"] == 197
    assert a["grade_artifact"] != "sft/runs/r3_baseline/grade_arm_4bit.json"
    assert contract["derived"]["arm_exists"] is False


def test_prompt_path_is_ast_located_and_unambiguous(contract):
    p = contract["derived"]["arm_eval"]["prompt_construction"]
    assert p["path"] == "sft.kaggle.kernel_r3._render"
    assert p["located_by"] == "ast"
    assert TP.locate_prompt_path() == p


def test_void_conditions_and_the_six_forbidden_items(contract):
    assert len(contract["void_conditions"]["any_one_voids_the_run"]) == 5
    assert "197" in contract["void_conditions"]["any_one_voids_the_run"][0]
    forbidden = contract["forbidden"]
    assert forbidden, "the forbidden list must be present and non-empty"
    for want in ("re-keying the sort", "TEMPLATED_SEQ_CAP", "re-applying the yield gate",
                 "84-pair artifact", "re-measuring base@4bit", "P1-P4 threshold"):
        assert any(want in item for item in forbidden), f"forbidden list omits {want!r}"


def test_secondary_is_non_confirmatory_and_declares_the_limitation(contract):
    s = contract["secondary_descriptive"]
    assert "NON-CONFIRMATORY" in s["status"]
    assert s["computed"] == "for BOTH arms or for NEITHER"
    assert "NO EXTERNAL-VALIDITY OR MECHANISM CLAIM MAY BE MADE ACROSS fsm OR shift" \
        in s["declared_limitation"]


# ---------------------------------------------------------------- E. the two refusals
def test_preflight_refuses_without_d103(tmp_path):
    """The refusal is a TEST, not a comment: a contract that can be written and then justified is
    not a pre-registration."""
    empty = tmp_path / "DECISIONS.md"
    empty.write_text("2026-08-08 | D102 - something else entirely\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="carries no D103 entry"):
        TP.require_d103(empty)
    assert TP.require_d103() == "D103"


def test_smoke_refuses_a_real_path():
    """STEP E may touch NOTHING real. Both refusals exist: by LOCATION (anything under sft/runs/)
    and by BYTES (any protected sha, wherever it sits)."""
    with pytest.raises(SystemExit, match="resolves inside"):
        TP.refuse_real_artifact(TP.GRADE_BASE)
    with pytest.raises(SystemExit, match="resolves inside"):
        TP.refuse_real_artifact(REPO / "sft/runs/r3_pairs/pairs.jsonl")
    assert TP.GRADE_BASE_SHA256 in TP.PROTECTED_SHAS
    assert PAIRS_SHA256 in TP.PROTECTED_SHAS


def test_smoke_by_bytes_refuses_a_protected_copy_outside_runs(tmp_path):
    """NEGATIVE CONTROL on the second refusal: a protected artifact COPIED out of sft/runs/ passes
    the location check and must still be refused on its bytes."""
    victim = tmp_path / "innocent_name.json"
    victim.write_bytes((REPO / "sft/runs/r3_pairs/r3_pair_yield_result.json").read_bytes())
    with pytest.raises(SystemExit, match="PROTECTED sha"):
        TP.refuse_real_artifact(victim)


def test_the_stop_rule_still_has_not_run_for_real():
    """D80/D104. The module produces a decision object on SYNTHETIC input (proved by the R3-3o
    execution); it has still never seen a real grade artifact, and the arm it would score does not
    exist."""
    assert not TP.ARM_GRADE.exists()
