"""R3-2n — offline tests for drift forensics: classifier, identity/offset, flip cross-tab, P0 sha.

Synthetic fixtures + the real (immutable) input files; NO verifier is invoked on the host — the
P0 regrade's grade_problem is monkeypatched with a stub so the sha-immutability plumbing is proven
without iverilog. Runs on the host AND in the docker gate.
"""
import pytest

from sft.eval import r3_drift_forensics as F


# ---------------------------------------------------------------- C. classifier (all 5 labels)
def test_classify_verifier_drift():
    # P0 regrade != 59/155 -> the grader moved, regardless of identity/versions
    assert F.classify((58, 155), 1.0, False) == "VERIFIER_DRIFT"
    assert F.classify((60, 155), 0.0, True) == "VERIFIER_DRIFT"


def test_classify_quant_after_all():
    # P0 == 59/155 AND generations reproduced (identity >= 0.90) -> residual gap is quantization
    assert F.classify((59, 155), 0.95, False) == "QUANT_AFTER_ALL"
    assert F.classify((59, 155), 0.90, True) == "QUANT_AFTER_ALL"  # boundary inclusive


def test_classify_generation_drift():
    # P0 == 59/155 AND identity < 0.90 AND a recorded version differs -> stack changed the text
    assert F.classify((59, 155), 0.5, True) == "GENERATION_DRIFT"


def test_classify_nondeterminism_only():
    # P0 == 59/155 AND identity < 0.90 AND NO differing version -> same stack, different text
    assert F.classify((59, 155), 0.5, False) == "NONDETERMINISM_ONLY"
    assert F.classify((59, 155), 0.899, False) == "NONDETERMINISM_ONLY"  # just under boundary


def test_classify_branch_f():
    assert F.classify(None, 0.0, False, gens_present=False) == "R1C_GENERATIONS_MISSING"


def test_every_label_has_a_consequence():
    for label in ("VERIFIER_DRIFT", "GENERATION_DRIFT", "NONDETERMINISM_ONLY",
                  "QUANT_AFTER_ALL", "R1C_GENERATIONS_MISSING"):
        assert F.CONSEQUENCE[label]  # non-empty string


# ---------------------------------------------------------------- P1. identity / offset
def test_first_divergence_identical():
    assert F._first_divergence("module x;", "module x;") is None


def test_first_divergence_midstring():
    assert F._first_divergence("module abc", "module xbc") == 7


def test_first_divergence_prefix():
    # one is a strict prefix of the other -> offset == len of shorter
    assert F._first_divergence("module", "module x") == 6
    assert F._first_divergence("module x", "module") == 6


def test_offset_bucket_bins():
    assert F._offset_bucket(None) == "identical"
    assert F._offset_bucket(0) == "0"
    assert F._offset_bucket(5) == "1-9"
    assert F._offset_bucket(9) == "1-9"
    assert F._offset_bucket(10) == "10-49"
    assert F._offset_bucket(199) == "50-199"
    assert F._offset_bucket(999) == "200-999"
    assert F._offset_bucket(1000) == "1000+"


# ---------------------------------------------------------------- P1. flip cross-tab (pure logic)
def test_crosstab_all_quadrants():
    # t1 flip on identical text (=>grader); t2 flip on divergent text (=>generation);
    # t3 concordant pass; t4 concordant fail (no flip). t5 ignored (not in identity set).
    r1c = {"t1": True, "t2": True, "t3": True, "t4": False, "t5": True}
    legb = {"t1": False, "t2": False, "t3": True, "t4": False, "t5": False}
    ident = {"t1": True, "t2": False, "t3": True, "t4": False}  # t5 absent
    ct = F._crosstab(r1c, legb, ident)
    assert ct["n_flips"] == 2
    assert ct["flips_on_identical_text"] == 1
    assert ct["flips_on_divergent_text"] == 1
    assert ct["flip_ids"] == ["t1", "t2"]


def test_crosstab_no_flips():
    r1c = {"a": True, "b": False}
    ct = F._crosstab(r1c, dict(r1c), {"a": True, "b": True})
    assert ct == {"n_flips": 0, "flips_on_identical_text": 0,
                  "flips_on_divergent_text": 0, "flip_ids": []}


# ---------------------------------------------------------------- P0. sha immutability (stubbed)
def _stub_grade(passing):
    def _g(problem, rtl, abstained=False, *, timeout_s=10.0):
        return {"id": problem["id"],
                "signals": {"compiles": passing, "simulates": passing, "tests_passed": passing,
                            "synthesizes": True, "latches_inferred": False},
                "timed_out": False, "functional_pass": passing, "synth_clean": True,
                "abstained": abstained}
    return _g


def test_regrade_leaves_r1c_preds_sha_unchanged(monkeypatch, tmp_path):
    """P0 asserts its own immutability; prove the plumbing without the verifier, and prove it does
    NOT write to the R1c preds file (redirect the output to a temp path)."""
    import eval.harness as H
    monkeypatch.setattr(H, "grade_problem", _stub_grade(True))
    monkeypatch.setattr(F, "REGRADE_OUT", tmp_path / "regrade.json")

    before = F._sha_file(F.R1C_GENS)
    out = F.regrade_r1c(timeout_s=1.0)
    after = F._sha_file(F.R1C_GENS)
    assert before == after
    assert out["r1c_preds_sha256"] == before
    # stub passes everything -> now == n public rows; the structure is well-formed
    assert out["public"]["now"] == [155, 155]
    assert out["reproduced"] is False  # 155 != 59, so this stub run is not a reproduction


# ---------------------------------------------------------------- integrity: this unit touches nothing
def test_pure_passes_do_not_mutate_referents():
    """text_identity_diff / version_diff / flip_crosstab only READ; the referent + staged file
    and the R1c preds are byte-unchanged after they run."""
    watched = [F.GRADE_A, F.LEGB_PREDS, F.R1C_GENS]
    before = {str(p): F._sha_file(p) for p in watched}
    p1 = F.text_identity_diff()
    F.flip_crosstab(p1["_identity_by_id"])
    F.version_diff()
    after = {str(p): F._sha_file(p) for p in watched}
    assert before == after


def test_text_identity_diff_shape_on_real_data():
    p1 = F.text_identity_diff()
    assert p1["n"] == 155
    assert 0.0 <= p1["identity_rate"] <= 1.0
    assert sum(p1["offset_histogram"].values()) == 155
    assert len(p1["worst_examples"]) <= 5
    for ex in p1["worst_examples"]:
        assert len(ex["r1c_400"]) <= 400 and len(ex["legb_400"]) <= 400


def test_version_diff_records_unrecorded_as_finding():
    p2 = F.version_diff()
    # neither R1c nor leg B recorded library versions -> all keys unrecorded, none 'differs'
    assert p2["any_differs"] is False
    assert set(p2["unrecorded"]) == set(F.VERSION_KEYS)


def test_immutable_shas_match_provenance():
    shas = F._immutable_shas()
    assert shas["r3_baseline_preds_352"] == shas["r3_baseline_preds_352_provenance"]
