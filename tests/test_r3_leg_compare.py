"""R3-2m — offline tests for the leg-compare verdict, ingest integrity, and staging.

Synthetic fixtures only: no model, no network, no verifier. Runs on the host AND in the docker
gate. Proves the stats against hand-computed values, classify() over all three labels, the staging
refusals + idempotency, verify_ingest hard-fails, and that the grader's default path is unchanged.
"""
import inspect
import json

import pytest

from sft.data import stage_r3_baseline_352 as S
from sft.eval import grade_r2f as G
from sft.eval import r3_leg_compare as LC


# ---------------------------------------------------------------- stats
def test_wilson_ci_hand_values():
    lo, hi = LC.wilson_ci(5, 10, 0.95)          # textbook symmetric case
    assert lo == pytest.approx(0.2366, abs=1e-3)
    assert hi == pytest.approx(0.7634, abs=1e-3)
    lo0, hi0 = LC.wilson_ci(0, 10, 0.95)
    assert lo0 == pytest.approx(0.0, abs=1e-3)
    assert hi0 == pytest.approx(0.2775, abs=1e-3)
    assert LC.wilson_ci(0, 0) == (0.0, 1.0)


def test_mcnemar_exact_hand_values():
    assert LC.mcnemar_exact(0, 0) == 1.0
    assert LC.mcnemar_exact(3, 0) == pytest.approx(0.25, abs=1e-9)      # 2 * C(3,0)/2^3
    assert LC.mcnemar_exact(10, 1) == pytest.approx(24 / 2048, abs=1e-9)
    assert LC.mcnemar_exact(5, 5) == 1.0                               # symmetric -> capped at 1


def test_classify_all_three_labels():
    # p<0.05, B>A, Wilson(B) contains 0.381
    assert LC.classify(0.01, 0.297, 0.381, (0.30, 0.46)) == "QUANT_EXPLAINS_DROP"
    # p>=0.05 and Wilson(B) excludes 0.381
    assert LC.classify(0.5, 0.297, 0.30, (0.22, 0.36)) == "STACK_DRIFT"
    # p>=0.05 but Wilson(B) contains 0.381 -> neither -> MIXED
    assert LC.classify(0.5, 0.297, 0.35, (0.30, 0.46)) == "MIXED_UNRESOLVED"
    # p<0.05 but B<A -> not QUANT, Wilson contains -> not DRIFT -> MIXED
    assert LC.classify(0.01, 0.35, 0.30, (0.24, 0.38)) == "MIXED_UNRESOLVED"


# ---------------------------------------------------------------- staging preconditions
def _mk_rows(public_ids):
    a = [{"leg": "A_4bit_nf4", "id": i, "split": "public"} for i in public_ids]
    a += [{"leg": "A_4bit_nf4", "id": f"h{j}", "split": "held"} for j in range(S.N_A - len(public_ids))]
    b = [{"leg": "B_float16_unquantized", "id": i, "split": "public"} for i in public_ids]
    return a, b


PUBLIC = [f"pub{i}" for i in range(S.N_B)]      # 155 synthetic public ids


def test_check_preconditions_passes_on_clean_split():
    a, b = _mk_rows(PUBLIC)
    S.check_preconditions(a, b, set(PUBLIC))     # must not raise


def test_staging_refuses_worktree_with_legA_row():
    a, b = _mk_rows(PUBLIC)
    b[0] = {"leg": "A_4bit_nf4", "id": "pub0", "split": "public"}   # a leg-A row leaked into worktree
    with pytest.raises(SystemExit, match="P2"):
        S.check_preconditions(a, b, set(PUBLIC))


def test_staging_refuses_wrong_row_counts():
    a, b = _mk_rows(PUBLIC)
    with pytest.raises(SystemExit, match="P2"):
        S.check_preconditions(a, b[:-1], set(PUBLIC))     # 154 leg-B rows
    with pytest.raises(SystemExit, match="P1"):
        S.check_preconditions(a[:-1], b, set(PUBLIC))     # 196 leg-A rows


def test_staging_refuses_legB_ids_differ_from_public_split():
    a, b = _mk_rows(PUBLIC)
    b[0] = {"leg": "B_float16_unquantized", "id": "NOT_IN_SPLIT", "split": "public"}
    with pytest.raises(SystemExit, match="P3"):
        S.check_preconditions(a, b, set(PUBLIC))


def test_staging_idempotent_predicate():
    text = "some staged bytes\n"
    prov = {"staged_sha256": S._sha(text)}
    assert S.is_noop(text, prov) is True
    assert S.is_noop(text + "x", prov) is False
    assert S.is_noop(text, None) is False


# ---------------------------------------------------------------- verify_ingest
A_LC = {"revision": None, "load_in_4bit": True, "quant_type": "nf4",
        "dtype": "float16", "compute_dtype": "float16", "device_map": "{'': 0}"}
B_LC = {"revision": None, "load_in_4bit": False, "quant_type": None,
        "dtype": "float16", "compute_dtype": "float16", "device_map": "auto"}


def _write_staged(tmp_path, *, mutate_legA=False, b_load_in_4bit=False):
    a = [{"leg": "A_4bit_nf4", "id": f"pub{i}", "split": "public",
          "completion": "a", "load_config": A_LC} for i in range(S.N_B)]
    a += [{"leg": "A_4bit_nf4", "id": f"h{j}", "split": "held",
           "completion": "a", "load_config": A_LC} for j in range(S.N_A - S.N_B)]
    blc = dict(B_LC, load_in_4bit=True) if b_load_in_4bit else B_LC
    b = [{"leg": "B_float16_unquantized", "id": f"pub{i}", "split": "public",
          "completion": "b", "load_config": blc} for i in range(S.N_B)]
    lines = [json.dumps(r) for r in a + b]
    head_sha = LC._sha(LC._canon(lines[:S.N_A]))     # provenance records the UNMUTATED head sha
    if mutate_legA:
        lines[0] = json.dumps(dict(a[0], completion="MUTATED"))
    preds = tmp_path / "preds.jsonl"
    preds.write_text("".join(ln + "\n" for ln in lines), encoding="utf-8")
    prov = tmp_path / "prov.json"
    prov.write_text(json.dumps({"head_blob_sha256": head_sha}), encoding="utf-8")
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"eval_decode": {"do_sample": False, "gen_max_new_tokens": 1024}}),
                    encoding="utf-8")
    return preds, prov, meta


def test_verify_ingest_passes_on_clean_staged(tmp_path):
    preds, prov, meta = _write_staged(tmp_path)
    out = LC.verify_ingest(preds, prov, meta)
    assert out["rows"] == S.N_A + S.N_B
    assert out["leg_a"] == S.N_A and out["leg_b"] == S.N_B
    assert out["prompt_parity"] == "unavailable"       # synthetic rows carry no prompt
    assert out["decode_source"] == "meta.eval_decode"


def test_verify_ingest_fails_on_mutated_legA_row(tmp_path):
    preds, prov, meta = _write_staged(tmp_path, mutate_legA=True)
    with pytest.raises(SystemExit, match="byte-identical"):
        LC.verify_ingest(preds, prov, meta)


def test_verify_ingest_fails_on_legB_load_in_4bit(tmp_path):
    preds, prov, meta = _write_staged(tmp_path, b_load_in_4bit=True)
    with pytest.raises(SystemExit, match="load_in_4bit"):
        LC.verify_ingest(preds, prov, meta)


# ---------------------------------------------------------------- grader default unchanged
def test_grader_leg_default_is_none_and_identity():
    # default arg is None -> run() does not filter
    assert inspect.signature(G.run).parameters["leg"].default is None
    rows = [{"id": "1", "leg": "A_x"}, {"id": "2", "leg": "B_x"}]
    assert G._filter_leg(rows, None) is rows          # identity: byte-for-byte unchanged
    assert G._filter_leg(rows, "B") == [{"id": "2", "leg": "B_x"}]
    assert G._filter_leg(rows, "A") == [{"id": "1", "leg": "A_x"}]
