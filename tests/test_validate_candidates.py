"""R3-2a — the candidate-ingest validator (sft/pref/validate_candidates). MACHINERY only: no
GPU, no training, no real data. Fixtures live under tests/fixtures/r3/; any non-UTF-8 case is
written to tmp_path (never a committed binary artifact). Part of the offline docker unit gate.
"""
from pathlib import Path

import pytest

import sft.pref.validate_candidates as vc
from sft.pref import build_pairs as B

FIX = Path(__file__).parent / "fixtures" / "r3"
POOL = str(FIX / "pool_stub.jsonl")
GOLDEN = str(FIX / "candidates_good.jsonl")


def _cli(tmp_path, capsys, args):
    code = vc.main(args + ["--out", str(tmp_path / "rep.json")])
    cap = capsys.readouterr()
    return code, cap.out + cap.err


# --- golden passes both levels -----------------------------------------------

def test_golden_structural_passes(tmp_path, capsys):
    code, _ = _cli(tmp_path, capsys, ["--candidates", GOLDEN])
    assert code == 0


def test_golden_strict_passes(tmp_path, capsys):
    code, out = _cli(tmp_path, capsys, ["--candidates", GOLDEN, "--pool", POOL, "--strict"])
    assert code == 0 and "8-gram overlap" in out


# --- one broken fixture per HARD-FAIL class (exit code + precise message) -----

@pytest.mark.parametrize("fixture,substr", [
    ("candidates_wrong_seed.jsonl", "not in sampled band"),
    ("candidates_wrong_temp.jsonl", "decode param 'temperature'"),
    ("candidates_greedy_params.jsonl", "decode param 'do_sample'"),
    ("candidates_dup_id.jsonl", "duplicate candidate_idx"),
])
def test_structural_hard_fail(tmp_path, capsys, fixture, substr):
    code, out = _cli(tmp_path, capsys, ["--candidates", str(FIX / fixture)])
    assert code == 1 and substr in out


@pytest.mark.parametrize("fixture,substr", [
    ("candidates_missing_prompt.jsonl", "in pool but missing from candidates"),
    ("candidates_k_off.jsonl", "expected k=8"),
    ("candidates_extra_prompt.jsonl", "in candidates but not in pool"),
])
def test_strict_coverage_hard_fail(tmp_path, capsys, fixture, substr):
    code, out = _cli(tmp_path, capsys,
                      ["--candidates", str(FIX / fixture), "--pool", POOL, "--strict"])
    assert code == 1 and substr in out


def test_non_utf8_hard_fail(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b'{"prompt_id":"and2","candidate_idx":0,"seed":20260729,"completion":"x\xff"}\n')
    code, out = _cli(tmp_path, capsys, ["--candidates", str(bad)])
    assert code == 1 and "non-UTF-8" in out


def test_strict_requires_pool(tmp_path, capsys):
    code, out = _cli(tmp_path, capsys, ["--candidates", GOLDEN, "--strict"])
    assert code == 2 and "requires --pool" in out


# --- report-only diagnostics present + never a gate --------------------------

def test_diagnostics_shape_strict():
    rep = vc.strict(GOLDEN, POOL)
    d = rep.diagnostics
    assert rep.ok
    assert set(d["intra_prompt_diversity"]["by_source"]) == {"original", "templated_seq"}
    assert d["intra_prompt_diversity"]["overall"]["mean_distinct"] == 8.0
    for key in ("empty_or_whitespace_rate", "truncation_proxy_rate", "overlap_8gram"):
        assert key in d


# --- R3-2d: the run-config record (decode params + load config) ---------------
# Before R3-2d these assertions had nothing to read: the per-row schema is
# {prompt_id, candidate_idx, seed, completion} with NO decode params and NO load config, so the
# decode-param check only ever fired on hand-tampered rows. kernel_r3 now writes a sidecar
# run-config record and the validator asserts it against the IMPORTED kernel constants.

def test_meta_greedy_eval_config_hard_fails(tmp_path, capsys):
    code, out = _cli(tmp_path, capsys,
                     ["--candidates", GOLDEN, "--meta", str(FIX / "meta_greedy_eval.json")])
    assert code == 1 and "GREEDY eval config" in out


def test_meta_load_config_mismatch_hard_fails(tmp_path, capsys):
    code, out = _cli(tmp_path, capsys,
                     ["--candidates", GOLDEN, "--meta", str(FIX / "meta_wrong_load.json")])
    assert code == 1 and "load_config" in out and "load_in_4bit" in out


def test_strict_requires_the_run_config_record(tmp_path, capsys):
    # a candidates file with no sidecar meta cannot pass --strict (real kernel output always has one)
    bare = tmp_path / "bare.jsonl"
    bare.write_text(Path(GOLDEN).read_text(encoding="utf-8"), encoding="utf-8")
    code, out = _cli(tmp_path, capsys,
                     ["--candidates", str(bare), "--pool", POOL, "--strict"])
    assert code == 1 and "missing run-config record" in out


def test_good_meta_recorded_in_report():
    rep = vc.structural(GOLDEN, str(FIX / "candidates_good.meta.json"))
    assert rep.ok and rep.diagnostics["run_config"]["present"] is True
    assert rep.diagnostics["run_config"]["load_config"]["load_in_4bit"] is True


# --- byte-identical idempotence (DoD: run twice -> cmp identical) -------------

def test_report_byte_identical(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for out in (a, b):
        vc.main(["--candidates", GOLDEN, "--pool", POOL, "--strict", "--out", str(out)])
    assert a.read_bytes() == b.read_bytes()


# --- STEP 2: build_pairs entry guard -----------------------------------------

def test_build_pairs_guard_rejects_malformed(tmp_path):
    with pytest.raises(SystemExit, match="candidate validation failed"):
        B.build(str(FIX / "candidates_wrong_seed.jsonl"), tmp_path / "p.jsonl", seed=B.SEED)


def test_build_pairs_own_fixture_still_passes_structural():
    # the small pre-graded R3-1 pair fixture (seeds all == base) must still pass the guard
    assert vc.structural(str(B.FIXTURE_CANDS)).ok
