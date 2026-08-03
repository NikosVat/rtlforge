"""R3-2d STEPS 3+5 — the dtype-matched baseline kernel and the within-dtype R2f recompare.

MACHINERY only: no GPU, no training, no real data. The kernel module must stay import-safe on the
host (no torch at module level) so these run in the offline docker gate.
"""
import ast
import json
import sys
import types
from pathlib import Path

import pytest

from sft.eval import grade_r2f as G
from sft.eval import r2f_recompare as RC
from sft.kaggle import kernel_r3 as K
from sft.kaggle import kernel_r3_baseline as B
from tests.test_kernel_importable import identity_print_indices

KAGGLE = Path(__file__).resolve().parent.parent / "sft" / "kaggle"


class _FakeTorch:
    """No-torch stand-in for _run_leg's end-of-leg VRAM release (the gate image has no torch).
    `alloc_gib` is the GiB reported after cleanup — set high to exercise the WARNING path."""

    def __init__(self, alloc_gib=0.0):
        gib = alloc_gib

        class _Cuda:
            @staticmethod
            def empty_cache():
                pass

            @staticmethod
            def memory_allocated():
                return int(gib * 2 ** 30)

        self.cuda = _Cuda()


# --- STEP 3: the baseline kernel ---------------------------------------------

def test_identity_sentinel_is_distinct_and_first():
    assert B.KERNEL_UNIT == "R3-2d"
    assert B.KERNEL_IDENTITY == "[kernel] unit=R3-2d script=kernel_r3_baseline.py"
    assert B.KERNEL_UNIT != K.KERNEL_UNIT          # never confusable with the candidate kernel
    # R3-2f: the identity prints ahead of the bootstrap and every sft import, so an IMPORT-time
    # crash still names the kernel. R3-2q-a put it behind a top-level `if __name__ == "__main__":`
    # (importing the kernel must be silent) at the SAME place in the file, so the run-time ordering
    # is unchanged. Full ordering is asserted by AST in tests/test_kernel_importable.py; here just
    # pin that it happens at the top of the module body.
    tree = ast.parse((KAGGLE / "kernel_r3_baseline.py").read_text(encoding="utf-8"))
    assert identity_print_indices(tree), "identity sentinel must print at the top of the module"


# --- R3-2f STEP 3: a SMOKE probe can never be mistaken for the measurement ----

def test_smoke_output_never_shares_the_real_artifact_path():
    assert B.SMOKE_OUT_NAME != B.OUT_NAME
    assert "smoke" in B.SMOKE_OUT_NAME.lower() and "smoke" not in B.OUT_NAME.lower()


def test_grade_refuses_smoke_rows_and_smoke_filenames(tmp_path):
    from sft import preds_schema
    row = {"id": "and2", "split": "public", "completion": "```verilog\nmodule m; endmodule\n```"}
    tagged = tmp_path / "preds.jsonl"            # real name, but rows carry the flag
    tagged.write_text(json.dumps({**row, preds_schema.SMOKE_FIELD: True}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="SMOKE ARTIFACT REFUSED"):
        G.run(str(tagged), str(tmp_path / "grade.json"))
    named = tmp_path / B.SMOKE_OUT_NAME          # clean rows, but a smoke name
    named.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="SMOKE ARTIFACT REFUSED"):
        G.run(str(named), str(tmp_path / "grade.json"))


def test_validate_candidates_refuses_smoke(tmp_path):
    import sft.pref.validate_candidates as vc
    from sft import preds_schema
    cand = {"prompt_id": "and2", "candidate_idx": 0, "seed": K.SAMPLING_SEED, "completion": "x"}
    tagged = tmp_path / "r3_candidates.jsonl"
    tagged.write_text(json.dumps({**cand, preds_schema.SMOKE_FIELD: True}) + "\n", encoding="utf-8")
    rep = vc.structural(str(tagged))
    assert not rep.ok and "SMOKE ARTIFACT REFUSED" in rep.errors[0]
    named = tmp_path / "r3_smoke_candidates.jsonl"
    named.write_text(json.dumps(cand) + "\n", encoding="utf-8")
    rep = vc.structural(str(named))
    assert not rep.ok and "SMOKE ARTIFACT REFUSED" in rep.errors[0]


def test_eval_decode_is_the_frozen_r1c_greedy_config():
    # the ONLY thing that differs from R1c is the load config — decode must be byte-identical
    assert B.R3_EVAL_DECODE == G.R1C_DECODE == {"do_sample": False, "gen_max_new_tokens": 1024}
    src = (KAGGLE / "kernel_r3_baseline.py").read_text(encoding="utf-8")
    for token in ("do_sample=True", "temperature=", "top_p="):
        assert token not in src, f"baseline kernel must not sample ({token!r} found)"


def test_no_training_and_no_adapter():
    src = (KAGGLE / "kernel_r3_baseline.py").read_text(encoding="utf-8")
    for token in ("Trainer", "SFTTrainer", "PeftModel", "get_peft_model", "adapter_dir",
                  ".train()", "r2f_adapter"):
        assert token not in src, f"EVAL-ONLY kernel references training/adapter symbol {token!r}"


def test_leg_a_is_the_arm_config_and_leg_b_is_r1c():
    assert B.LEG_A["load_config"]["load_in_4bit"] is True
    assert B.LEG_A["load_config"] == K.LOAD_CONFIG          # exactly the arm's load config
    assert B.LEG_B["load_config"]["load_in_4bit"] is False   # R1c float16 unquantized
    # Leg B MUST be R1c's exact load config (that is what makes it a reproduction, not a new arm),
    # incl device_map="auto" so unquantized fp16 shards across both T4s instead of OOMing one (R3-2j).
    assert B.LEG_B["load_config"] == dict(G.R1C_LOAD_CONFIG)
    assert B.LEG_B["load_config"]["device_map"] == "auto"
    # the legs now differ in the quantization keys AND device_map (4-bit fits one T4, fp16 does not)
    diff = {k for k in B.LEG_A["load_config"]
            if B.LEG_A["load_config"][k] != B.LEG_B["load_config"][k]}
    assert diff == {"load_in_4bit", "quant_type", "device_map"}


def test_leg_a_covers_all_three_splits_and_runs_first():
    assert [lbl for _f, lbl in B.LEG_A_SPLITS] == ["held", "public", "probe"]
    assert [lbl for _f, lbl in B.LEG_B_SPLITS] == ["public"]
    src = (KAGGLE / "kernel_r3_baseline.py").read_text(encoding="utf-8")
    body = src.split("def main()", 1)[1]
    assert body.index("LEG_A_SPLITS") < body.index("LEG_B_SPLITS"), "leg A must complete first"


def test_resume_skips_written_rows(tmp_path):
    out = tmp_path / "preds.jsonl"
    rows = [{"id": "p1", "split": "public", "completion": "x", "leg": "A_4bit_nf4"},
            {"id": "p2", "split": "held", "completion": "y", "leg": "A_4bit_nf4"}]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"partial": ',
                   encoding="utf-8")   # trailing partial line from a killed session
    done = B._done_keys(str(out))
    assert ("A_4bit_nf4", "public", "p1") in done and ("A_4bit_nf4", "held", "p2") in done
    assert len(done) == 2               # the truncated line is ignored, not fatal


# --- R3-2i: SMOKE must print the [budget] projection ------------------------

def _smoke_dataset(tmp_path, n=2):
    """A minimal payload dir: public.jsonl with `n` id/prompt tasks the leg reads."""
    (tmp_path / "public.jsonl").write_text(
        "".join(json.dumps({"id": f"p{i}", "prompt": f"task {i}"}) + "\n" for i in range(n)),
        encoding="utf-8")
    return str(tmp_path)


def test_smoke_probe_fires_and_prints_budget_line(tmp_path, monkeypatch, capsys):
    """The full-run threshold is PROBE_CANDIDATES=16; smoke produces 2, so without the min() the
    probe would stay silent. Assert the [budget] line prints AND is flagged SMOKE/high-variance,
    with `total` still the full-run 197 (not the 2 completions actually run), plus the end-of-leg
    [realized] and [vram] lines (R3-2j)."""
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    monkeypatch.setattr(B, "_load_base", lambda cfg: (None, None, dict(cfg)))
    monkeypatch.setattr(B, "_greedy", lambda m, t, p: "```verilog\nmodule m; endmodule\n```")
    ds = _smoke_dataset(tmp_path)
    n = B._run_leg(B.LEG_A, ds, str(tmp_path / "out.jsonl"), (("public.jsonl", "public"),),
                   limit=2, budget_total=197, smoke=True)
    out = capsys.readouterr().out
    assert n == 2
    assert "[budget]" in out and "SMOKE projection" in out and "HIGH-VARIANCE" in out
    assert "projected_total=" in out and "adjusted=" in out   # the real _budget_or_abort line
    assert "budget=9.0h" in out                 # GEN_BUDGET_HOURS unchanged for the real run
    assert "[realized] leg A_4bit_nf4:" in out and "[vram] after leg A_4bit_nf4:" in out


def test_run_leg_warns_when_vram_not_released(tmp_path, monkeypatch, capsys):
    """The VRAM check is a WARNING, not a hard fail (the eventual OOM message is more useful)."""
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch(alloc_gib=5.0))   # > VRAM_CLEAR_GIB
    monkeypatch.setattr(B, "_load_base", lambda cfg: (None, None, dict(cfg)))
    monkeypatch.setattr(B, "_greedy", lambda m, t, p: "x")
    ds = _smoke_dataset(tmp_path)
    B._run_leg(B.LEG_A, ds, str(tmp_path / "out.jsonl"), (("public.jsonl", "public"),),
               limit=2, budget_total=197, smoke=True)
    out = capsys.readouterr().out
    assert "[vram] WARNING" in out and "5.00GiB" in out       # figure printed, run continues


def test_smoke_budget_abort_still_fires_when_projection_exceeds_budget(tmp_path, monkeypatch):
    """The smoke lower threshold must not disarm the guard: a projection over GEN_BUDGET_HOURS
    still raises (non-zero exit). Force it by pinning elapsed large via time.monotonic."""
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    monkeypatch.setattr(B, "_load_base", lambda cfg: (None, None, dict(cfg)))
    monkeypatch.setattr(B, "_greedy", lambda m, t, p: "x")
    ticks = iter([0.0] + [1.0e6] * 8)           # t0=0, every later read is 1e6s elapsed
    monkeypatch.setattr(B.time, "monotonic", lambda: next(ticks))
    ds = _smoke_dataset(tmp_path)
    with pytest.raises(SystemExit, match="ABORT"):
        B._run_leg(B.LEG_A, ds, str(tmp_path / "out.jsonl"), (("public.jsonl", "public"),),
                   limit=2, budget_total=197, smoke=True)


def test_leg_b_resume_skips_leg_a_rows(tmp_path, monkeypatch):
    """A Leg-B-only rerun against an artifact that already holds Leg A's rows must generate ONLY
    Leg B tasks (~155), not redo Leg A (R3-2j): _done_keys skips (leg, split, id) already on disk."""
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    monkeypatch.setattr(B, "_load_base", lambda cfg: (None, None, dict(cfg)))
    gen_ids = []
    monkeypatch.setattr(B, "_greedy", lambda m, t, p: gen_ids.append(p) or "x")
    # dataset: 2 public + 1 held + 1 probe task (the leg-A splits)
    (tmp_path / "public.jsonl").write_text(
        json.dumps({"id": "p0", "prompt": "pub0"}) + "\n" + json.dumps({"id": "p1", "prompt": "pub1"}) + "\n",
        encoding="utf-8")
    (tmp_path / "held_out.jsonl").write_text(json.dumps({"id": "h0", "prompt": "held0"}) + "\n", encoding="utf-8")
    (tmp_path / "r2f_probe.jsonl").write_text(json.dumps({"id": "pr0", "prompt": "probe0"}) + "\n", encoding="utf-8")
    out = tmp_path / "r3_baseline_preds.jsonl"
    # pre-seed the artifact with ALL of leg A's rows (as a completed leg A would leave)
    leg_a_rows = [{"id": "h0", "split": "held"}, {"id": "p0", "split": "public"},
                  {"id": "p1", "split": "public"}, {"id": "pr0", "split": "probe"}]
    out.write_text("".join(json.dumps({**r, "completion": "x", "leg": B.LEG_A["leg"]}) + "\n"
                           for r in leg_a_rows), encoding="utf-8")

    a = B._run_leg(B.LEG_A, str(tmp_path), str(out), B.LEG_A_SPLITS, budget_total=197)
    assert a == 0 and gen_ids == []              # leg A fully skipped — nothing regenerated

    b = B._run_leg(B.LEG_B, str(tmp_path), str(out), B.LEG_B_SPLITS, budget_total=155)
    assert b == 2                                # only the 2 public prompts, under leg B
    assert set(gen_ids) == {"pub0", "pub1"}      # exactly the leg-B (public) tasks were generated


# --- STEP 5: within-dtype R2f recompare (committed UNRUN) --------------------

def _grade(pass_ids, n=10, load=None):
    g = {"splits": {"public": {"problems": [
        {"id": f"p{i}", "functional_pass": i in pass_ids, "abstained": False}
        for i in range(n)]}}}
    if load is not None:
        g["load_config"] = load
    return g


FOURBIT = dict(K.LOAD_CONFIG)
FLOAT16 = dict(G.R1C_LOAD_CONFIG)


def test_recompare_refuses_cross_dtype():
    with pytest.raises(SystemExit, match="LOAD CONFIG DRIFT"):
        RC.recompare(_grade(set(range(4)), load=FLOAT16), _grade(set(range(6)), load=FOURBIT))


def test_recompare_refuses_when_load_config_absent():
    with pytest.raises(SystemExit, match="LOAD CONFIG MISSING"):
        RC.recompare(_grade(set(range(4))), _grade(set(range(6)), load=FOURBIT))


def test_recompare_within_dtype_computes_delta_and_mcnemar():
    base = _grade({0, 1, 2, 3}, load=FOURBIT)          # 4/10
    r2f = _grade({0, 1, 2, 3, 4, 5}, load=FOURBIT)     # 6/10, b=2 fixed, c=0 broken
    res = RC.recompare(base, r2f)
    assert res["within_dtype"] is True
    assert res["base_public_pass_at_1"] == 0.4 and res["r2f_public_pass_at_1"] == 0.6
    assert res["delta"] == 0.2
    assert res["mcnemar"]["b_fixed"] == 2 and res["mcnemar"]["c_broken"] == 0
    assert res["load_config"] == FOURBIT


def test_r2f_stored_predictions_are_still_committed():
    root = Path(__file__).resolve().parent.parent
    preds = root / "sft/runs/r2f_7b/preds.jsonl"
    assert preds.exists(), "R2f stored predictions are the input to the within-dtype recompare"
    lines = [ln for ln in preds.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert {"held", "public", "probe"} <= {json.loads(ln)["split"] for ln in lines}


# --- R3-2l: DERIVED (not declared) load config + single-source arm parity ------

class _FakeQC:
    """Stand-in for a loaded model's config.quantization_config (carries .to_dict())."""

    def __init__(self, **d):
        self._d = d

    def to_dict(self):
        return dict(self._d)


class _FakeModel:
    """Minimal loaded-HF-model stand-in: exposes .dtype and .config.quantization_config."""

    def __init__(self, dtype, qc=None):
        self.dtype = dtype
        self.config = types.SimpleNamespace(quantization_config=qc, torch_dtype=dtype)


def test_derive_reports_actual_not_requested_then_parity_fails():
    # The loophole (D54): a loader REQUESTS double_quant=False but the model REALLY loaded True.
    # derive_load_config must report the ACTUAL True, and assert_load_parity(requested, actual)
    # must then FAIL — a self-report can no longer launder a mismatched load into a matched record.
    requested = dict(K.R3_ARM_LOAD_CONFIG)                     # double_quant False
    model = _FakeModel("torch.float16", _FakeQC(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype="float16"))
    actual = K.derive_load_config(model, device_map=requested["device_map"],
                                  revision=requested["revision"])
    assert actual["double_quant"] is True                      # the model's truth, not the request
    with pytest.raises(SystemExit, match="LOAD CONFIG DRIFT"):
        G.assert_load_parity(requested, actual)


def test_derive_matches_arm_config_when_model_loads_as_requested():
    model = _FakeModel("torch.float16", _FakeQC(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=False, bnb_4bit_compute_dtype="float16"))
    actual = K.derive_load_config(model, device_map="{'': 0}", revision=None)
    assert actual == K.R3_ARM_LOAD_CONFIG                      # a faithful load derives the arm dict
    assert G.assert_load_parity(K.R3_ARM_LOAD_CONFIG, actual)["match"] is True


def test_arm_load_config_is_single_source_and_matches_committed_leg_a():
    # The guard that keeps the referent aligned with the arm BY CONSTRUCTION (R3-2l):
    #   kernel LOAD_CONFIG == R3_ARM_LOAD_CONFIG == the config recorded in the committed Leg A rows.
    assert K.LOAD_CONFIG == K.R3_ARM_LOAD_CONFIG               # kernel reads the single source
    assert B.LEG_A["load_config"] == K.R3_ARM_LOAD_CONFIG      # the baseline arm reads it too
    root = Path(__file__).resolve().parent.parent
    rows = [json.loads(ln) for ln in
            (root / "sft/data/r3_baseline_preds.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()]
    leg_a = [r for r in rows if r["leg"] == "A_4bit_nf4"]
    assert leg_a, "committed Leg A rows missing — the referent artifact must exist"
    for r in leg_a:
        assert r["load_config"] == K.R3_ARM_LOAD_CONFIG, f"Leg A row {r['id']} load_config drifted"
