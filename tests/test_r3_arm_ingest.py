"""R3-2u — tests for scripts/r3_arm_ingest.py.

Two layers, both stdlib-only so they run in the minimal R0 image (no host_only marker needed):

  A. CONTRACT tests against the REAL copied-back artifacts. These are what make the receipt an
     assertion rather than a report.
  B. FAILURE-MODE tests on synthetic fixtures in tmp_path. Every check the ingest performs owes a
     demonstration that it FIRES — a guard nobody has watched fail is a guard nobody knows works,
     which is exactly how 6e412c6's drift survived a green suite (D67).

Layer B never writes under sft/; it monkeypatches the module's path constants at tmp_path copies.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import r3_arm_ingest as I  # noqa: E402
from sft.eval import r3_p1_protocol as P  # noqa: E402
from sft.eval import r3_screen_audit as A  # noqa: E402

SCREEN_RUN_ID_PREFIX = "919b73d2"


# ============================================================ A. the REAL artifacts
def test_all_four_artifacts_present_and_non_empty():
    for name, path in I.ARTIFACTS.items():
        assert path.exists(), f"{name} absent at {path}"
        assert path.stat().st_size > 0, f"{name} empty"


def test_shape_is_197_rows_split_155_12_30():
    rec = I.ingest()
    assert rec["rows"] == 197
    assert rec["split_counts"] == {"public": 155, "held": 12, "probe": 30}
    assert rec["same_id_set_as_leg_a"] and rec["same_emission_order_as_leg_a"]


def test_exactly_one_run_id_and_it_collides_with_nothing():
    rec = I.ingest()
    nc = rec["run_id_non_collision"]
    assert nc["collides"] is False
    assert not rec["run_id"].startswith(SCREEN_RUN_ID_PREFIX)
    assert rec["run_id"] != nc["screen"]
    assert rec["run_id"] not in nc["base_preds"]


def test_every_row_carries_the_run_id():
    rows = P._read_jsonl(I.ARM_PREDS)
    assert {r["run_id"] for r in rows} == {I.ingest()["run_id"]}
    assert all(r.get(f) for r in rows for f in A.RUN_FIELDS)


def test_load_config_parity_is_read_from_the_rows_and_matches():
    """D65: BOTH sides come off the preds rows. grade_base_4bit.json records no load_config, so a
    parity check that read the grades would abort on LOAD CONFIG MISSING before computing anything."""
    parity = I.ingest()["load_config_parity"]
    assert parity["verdict"]["match"] is True
    for side in ("arm", "base_4bit_leg_a"):
        assert parity[side]["double_quant"] is False
        assert parity[side]["load_in_4bit"] is True
        assert parity[side]["quant_type"] == "nf4"
    assert parity["arm"] == parity["base_4bit_leg_a"]
    # and it is genuinely read from the rows, not from a config constant
    grade = json.loads(P.GRADE_A.read_text(encoding="utf-8"))
    assert "load_config" not in grade


def test_env_keys_are_measured_and_counted():
    env = I.ingest()["env"]
    assert env["n_measured"] == len(env["measured_keys"]) == 12
    assert set(env["measured_keys"]) == set(A.ENV_KEYS) | {"run_id"}
    assert env["screen_n"] == 197


def test_banner_carries_the_mode_line_and_the_rows_run_id():
    rec = I.ingest()
    text = I.ARM_BANNER.read_text(encoding="utf-8")
    assert "[mode]" in text and "path=arm" in text
    assert f"run_id={rec['run_id']}" in text
    assert rec["banner"]["run_id_matches_rows"] is True


def test_pip_freeze_is_present_and_non_trivial():
    """CONTRACTUAL for the arm (spec section 3) — the screen's was written and never copied back."""
    rec = I.ingest()
    assert rec["pip_freeze"]["lines"] >= I.MIN_PIP_FREEZE_LINES
    assert rec["pip_freeze"]["sha256"] == rec["sha256"]["arm_pip_freeze"]


def test_arm_preds_is_not_byte_identical_to_any_base_preds():
    rec = I.ingest()
    assert rec["anti_copy"]["byte_identical_to"] == []
    arm = I.ARM_PREDS.read_bytes()
    for p in I.BASE_PREDS_FILES:
        if p.exists():
            assert p.read_bytes() != arm


def test_identity_rate_is_reported_but_never_gated():
    """The rate is a MEASUREMENT, not a threshold. Under DETERMINISTIC_4BIT a high rate is what a
    deterministic path predicts; gating on it would fail the very determinism the screen certified."""
    idr = I.ingest()["identity_vs_base_4bit"]
    assert idr["gated"] is False
    assert idr["n_compared"] == 197
    assert 0.0 <= idr["rate"] <= 1.0


def test_receipt_is_reproducible(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert I.main(["--strict", "--out", str(a)]) == 0
    assert I.main(["--strict", "--out", str(b)]) == 0
    assert a.read_bytes() == b.read_bytes()


def test_receipt_records_the_resolved_grading_command():
    rec = I.ingest()
    assert rec["grade_out"] == "sft/runs/r3_baseline/grade_arm_4bit.json"
    assert "--preds sft/data/r3_arm_preds.jsonl" in rec["grade_cmd"]
    assert "sft.eval.grade_r2f" in rec["grade_cmd"]
    assert "--network=none" in rec["grade_cmd"]
    assert "--leg" not in rec["grade_cmd"], \
        "--leg selects A|B by prefix and would filter out every R3_ARM row"


def test_frozen_inputs_did_not_drift():
    assert I.ingest()["frozen_drift"] == []


# ============================================================ B. failure modes (synthetic)
def _stage(tmp_path, monkeypatch, *, rows=None, env=None, banner=None, pip_lines=200):
    """A conforming arm artifact set in tmp_path, then mutated by the caller's kwargs."""
    real = P._read_jsonl(I.ARM_PREDS)
    rows = real if rows is None else rows

    preds = tmp_path / "r3_arm_preds.jsonl"
    preds.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows),
                     encoding="utf-8", newline="\n")

    real_env = json.loads(I.ARM_ENV.read_text(encoding="utf-8"))
    env_p = tmp_path / "arm_env.json"
    env_p.write_text(json.dumps(real_env if env is None else env, indent=2, sort_keys=True),
                     encoding="utf-8", newline="\n")

    ban = tmp_path / "arm_banner.txt"
    ban.write_text(I.ARM_BANNER.read_text(encoding="utf-8") if banner is None else banner,
                   encoding="utf-8", newline="\n")

    pf = tmp_path / "arm_pip_freeze.txt"
    pf.write_text("".join(f"pkg{i}==1.0.{i}\n" for i in range(pip_lines)),
                  encoding="utf-8", newline="\n")

    monkeypatch.setattr(I, "ARM_PREDS", preds)
    monkeypatch.setattr(I, "ARM_ENV", env_p)
    monkeypatch.setattr(I, "ARM_BANNER", ban)
    monkeypatch.setattr(I, "ARM_PIP_FREEZE", pf)
    monkeypatch.setattr(I, "ARTIFACTS", {"arm_preds": preds, "arm_env": env_p,
                                         "arm_banner": ban, "arm_pip_freeze": pf})
    return {"preds": preds, "env": env_p, "banner": ban, "pip": pf}


def test_conforming_synthetic_set_passes(tmp_path, monkeypatch):
    """The control. Without it, every failure-mode test below could pass for the wrong reason."""
    _stage(tmp_path, monkeypatch)
    assert I.ingest()["rows"] == 197


def test_missing_file_refuses_and_names_it(tmp_path, monkeypatch, capsys):
    st = _stage(tmp_path, monkeypatch)
    st["pip"].unlink()
    with pytest.raises(SystemExit) as e:
        I.ingest()
    assert e.value.code == 2
    assert "arm_pip_freeze" in capsys.readouterr().err


def test_empty_pip_freeze_refuses(tmp_path, monkeypatch, capsys):
    st = _stage(tmp_path, monkeypatch)
    st["pip"].write_text("", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        I.ingest()
    assert e.value.code == 2
    assert "arm_pip_freeze" in capsys.readouterr().err


def test_trivial_pip_freeze_refuses(tmp_path, monkeypatch):
    _stage(tmp_path, monkeypatch, pip_lines=3)
    with pytest.raises(SystemExit, match="pip_freeze"):
        I.ingest()


def test_two_run_ids_refuses(tmp_path, monkeypatch):
    rows = [dict(r) for r in P._read_jsonl(I.ARM_PREDS)]
    rows[5]["run_id"] = "ffffffff-0000-0000-0000-000000000000"
    _stage(tmp_path, monkeypatch, rows=rows)
    with pytest.raises(SystemExit, match="distinct run_ids"):
        I.ingest()


def test_run_id_equal_to_the_screens_refuses(tmp_path, monkeypatch):
    screen_run_id = json.loads(A.SCREEN_ENV.read_text(encoding="utf-8"))["run_id"]
    rows = [dict(r, run_id=screen_run_id) for r in P._read_jsonl(I.ARM_PREDS)]
    _stage(tmp_path, monkeypatch, rows=rows)
    with pytest.raises(SystemExit, match="the screen's run_id"):
        I.ingest()
    assert screen_run_id.startswith(SCREEN_RUN_ID_PREFIX)


def test_declared_instead_of_measured_env_key_refuses(tmp_path, monkeypatch):
    env = json.loads(I.ARM_ENV.read_text(encoding="utf-8"))
    env["bitsandbytes"] = ""          # present but unresolved == inference, not measurement
    _stage(tmp_path, monkeypatch, env=env)
    with pytest.raises(SystemExit, match="MEASURED|INFERENCE|measurement"):
        I.ingest()


def test_missing_env_key_refuses(tmp_path, monkeypatch):
    env = json.loads(I.ARM_ENV.read_text(encoding="utf-8"))
    del env["torch"]
    _stage(tmp_path, monkeypatch, env=env)
    with pytest.raises(SystemExit):
        I.ingest()


def test_load_config_mismatch_double_quant_true_refuses(tmp_path, monkeypatch):
    """The D39/D56 confound: double_quant=True is a DIFFERENT load, so parity must refuse."""
    rows = []
    for r in P._read_jsonl(I.ARM_PREDS):
        r = dict(r)
        r["load_config"] = dict(r["load_config"], double_quant=True)
        rows.append(r)
    _stage(tmp_path, monkeypatch, rows=rows)
    with pytest.raises(SystemExit):
        I.ingest()


def test_wrong_row_count_refuses(tmp_path, monkeypatch):
    _stage(tmp_path, monkeypatch, rows=P._read_jsonl(I.ARM_PREDS)[:-1])
    with pytest.raises(SystemExit, match="id SET differs|split counts"):
        I.ingest()


def test_duplicate_task_id_refuses(tmp_path, monkeypatch):
    rows = [dict(r) for r in P._read_jsonl(I.ARM_PREDS)]
    rows[7]["id"] = rows[6]["id"]
    _stage(tmp_path, monkeypatch, rows=rows)
    with pytest.raises(SystemExit, match="id SET differs|id ORDER differs"):
        I.ingest()


def test_reordered_rows_refuse_even_with_the_right_id_set(tmp_path, monkeypatch):
    """set==True order==False is a FAIL, not a warning (contract section 5)."""
    rows = P._read_jsonl(I.ARM_PREDS)
    _stage(tmp_path, monkeypatch, rows=rows[1:2] + rows[0:1] + rows[2:])
    with pytest.raises(SystemExit, match="id ORDER differs"):
        I.ingest()


def test_banner_without_the_arm_path_refuses(tmp_path, monkeypatch):
    """`path=arm` is what discriminates the arm run from the baseline path in the banner."""
    st = _stage(tmp_path, monkeypatch)
    st["banner"].write_text(
        I.ARM_BANNER.read_text(encoding="utf-8").replace("path=arm", "path=baseline"),
        encoding="utf-8")
    with pytest.raises(SystemExit, match="path=arm"):
        I.ingest()


def test_banner_with_a_foreign_run_id_refuses(tmp_path, monkeypatch):
    """The banner's run_id must be the one ON THE ROWS — that tie is what makes it evidence."""
    st = _stage(tmp_path, monkeypatch)
    st["banner"].write_text("[mode] SCREEN_N=0 path=arm kernel_script=kernel_r3_baseline.py "
                            "run_id=deadbeef-0000-0000-0000-000000000000\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="run_id="):
        I.ingest()


def test_stamp_stripped_rows_refuse(tmp_path, monkeypatch):
    """Without a per-run stamp on EVERY row, a genuine run and a copy of Leg A are the same file."""
    rows = [{k: v for k, v in r.items() if k != "run_id"} for r in P._read_jsonl(I.ARM_PREDS)]
    _stage(tmp_path, monkeypatch, rows=rows)
    with pytest.raises(SystemExit, match="run_id|per-run field"):
        I.ingest()


def test_a_byte_identical_copy_of_the_base_preds_refuses(tmp_path, monkeypatch):
    """The anti-copy check, demonstrated firing."""
    st = _stage(tmp_path, monkeypatch)
    st["preds"].write_bytes(P.BASELINE_PREDS.read_bytes())
    monkeypatch.setattr(I, "BASE_PREDS_FILES", (P.BASELINE_PREDS, st["preds"]))
    with pytest.raises(SystemExit):
        I.ingest()
