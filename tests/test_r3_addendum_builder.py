"""R3-3q — the D106 ADDENDUM BUILDER, tested BEFORE any probe receipt exists.

PURE PYTHON. No GPU, no network, no trl, no torch, no subprocess, no git. Every receipt below is
SYNTHETIC and built in a temp dir; no real PROBE session has run, and nothing here is evidence of one.
Zero new skips.

What these assert is not that the addendum is *right*. It is that its SHAPE was fixed before the
observation: it closes exactly two fields, it refuses on every other divergence and NAMES the key, it
takes the REFUSAL form when the receipt says the environment cannot execute the frozen recipe, and it
cannot be re-emitted with a better answer once its first answer has been read.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import r3_addendum_build as AB  # noqa: E402
import r3_pref_probe as PP  # noqa: E402
from sft.kaggle import kernel_r3_pref as KP  # noqa: E402

# The receipt shape is NOT re-spelled here — R3-3p already built one over REAL signatures, and a
# second copy would drift from the kernel it is supposed to mirror.
from tests.test_r3_pref_kernel import (  # noqa: E402
    CONTRACT, CONTRACT_TEXT_SHA256, LegacyTrainer, _receipt,
)

# scripts/r3_pref_probe.py at b1f3c6b, by TEXT sha (the repo's convention — a CRLF checkout under
# core.autocrlf must not read as a moved file). The builder IMPORTS that validator rather than
# re-implementing it, so an edit to the validator must be a deliberate edit here too.
PROBE_FILE_SHA256 = "094b65cc08a31979c81403b0ffb5d856beaa02d110ab84bd29d92f8007a25d6c"


@pytest.fixture(scope="module")
def contract() -> dict:
    return json.loads(CONTRACT.read_text(encoding="utf-8"))


def _write(tmp_path: Path, receipt: dict, name="probe_receipt.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p


def _run(tmp_path: Path, receipt: dict, out_name="r3_train_addendum_01.json"):
    """The CLI, end to end, with --out pointed into a temp dir. Returns (rc, out_path)."""
    out = tmp_path / out_name
    return AB.main([str(_write(tmp_path, receipt)), "--out", str(out)]), out


# ------------------------------------------------------------------ STEP 2: one copy of the logic
def test_the_builder_imports_the_probe_validator_and_that_file_is_unchanged():
    assert AB.PROBE is PP, "the builder must use the ONE validator, not a private copy"
    got = PP._sha_text(Path(PP.__file__))
    assert got == PROBE_FILE_SHA256, (
        "scripts/r3_pref_probe.py moved since b1f3c6b. The builder's whole claim is that the "
        "resolution logic exists exactly once; re-verify it and re-pin this literal deliberately.")


def test_the_builder_contains_no_second_copy_of_the_resolution_logic():
    text = Path(AB.__file__).read_text(encoding="utf-8")
    for name in ("TOKENIZER_CANDIDATES", "REFERENCE_NAMES", "build_call"):
        assert f"def {name}" not in text and f"{name} =" not in text, (
            f"{name} is re-declared in the builder — that is the second copy D106 (b) forbids")


# --------------------------------------------------------------------------- STEP 3.1: the D106 gate
def test_the_builder_refuses_without_d106(tmp_path):
    stripped = tmp_path / "DECISIONS.md"
    stripped.write_text("2026-01-01 | D1 - something else | why | rejected\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        AB.require_d106(stripped)
    assert "D106" in str(e.value) and "Nothing written" in str(e.value)
    assert AB.require_d106() == "D106", "D106 must already be on disk in this repo"


# ---------------------------------------------------------------------- STEP 3.2: no receipt, no art
def test_the_builder_refuses_when_the_receipt_does_not_exist(tmp_path):
    missing = tmp_path / "nope" / "probe_receipt.json"
    out = tmp_path / "r3_train_addendum_01.json"
    with pytest.raises(SystemExit) as e:
        AB.main([str(missing), "--out", str(out)])
    assert "NO RECEIPT AT" in str(e.value) and str(missing) in str(e.value)
    assert not out.exists(), "a refusal must write nothing"


# ------------------------------------------------------------------------ STEP 3.3: the contract sha
def test_the_builder_refuses_a_receipt_naming_other_contract_bytes(tmp_path):
    bad = _receipt()
    bad["contract"] = {"name": KP.CONTRACT_NAME, "text_sha256": "0" * 64}
    with pytest.raises(SystemExit) as e:
        _run(tmp_path, bad)
    assert "RECEIPT CONTRACT SHA MISMATCH" in str(e.value)
    assert not (tmp_path / "r3_train_addendum_01.json").exists()


# ------------------------------------------------------------- STEP 3.4: anything the validator reds
def test_the_builder_refuses_a_receipt_the_validator_rejects(tmp_path):
    with pytest.raises(SystemExit) as e:
        _run(tmp_path, _receipt(trained=True))
    msg = str(e.value)
    assert "NOT A PROBE RECEIPT" in msg and "Nothing written" in msg
    assert not (tmp_path / "r3_train_addendum_01.json").exists()


# ------------------------------------------------------ STEP 3.5: the anti-post-hoc-tuning check
def test_a_receipt_that_also_retunes_a_hyperparameter_is_refused_and_the_key_is_named(tmp_path):
    """The whole point of D106 (a): the addendum closes the library and NOTHING else. A receipt
    carrying beta=0.2 is a different pre-registration, not an addendum."""
    tuned = _receipt()
    assert tuned["resolved_call"]["config_kwargs"]["beta"] == 0.1
    tuned["resolved_call"]["config_kwargs"]["beta"] = 0.2
    with pytest.raises(SystemExit) as e:
        _run(tmp_path, tuned)
    msg = str(e.value)
    assert "'beta'" in msg, f"the divergent key must be NAMED, got: {msg}"
    assert "0.1" in msg and "0.2" in msg
    assert not (tmp_path / "r3_train_addendum_01.json").exists()


def test_divergent_key_returns_none_on_a_faithful_receipt(contract):
    assert AB.divergent_key(_receipt(), contract) is None


# ------------------------------------------------------------------------- STEP 3.6a: the CLOSE form
def test_close_writes_exactly_the_two_library_fields_and_nothing_else_moves(tmp_path, contract):
    before = CONTRACT.read_bytes()
    rc, out = _run(tmp_path, _receipt())
    assert rc == 0
    obj = json.loads(out.read_text(encoding="utf-8"))

    assert obj["satisfied"] is True
    assert obj["training"] == {"library": {"name": "trl", "version": "0.0.0-synthetic"}}, (
        "the addendum's training block carries the library and nothing else")
    assert obj["closed_fields"] == ["training.library.name", "training.library.version"]
    assert obj["contract_text_sha256"] == CONTRACT_TEXT_SHA256
    assert obj["unsatisfiable_key"] is None

    # THE CONTRACT IS NOT EDITED AND NOT RE-PINNED (D105 a, D106 a).
    assert CONTRACT.read_bytes() == before
    assert contract["training"]["library"]["name"] is None

    # and nothing the addendum reports contradicts the frozen recipe
    for slot, names, value_of in KP.CONFIG_SLOTS:
        name = next(n for n in names if n in obj["resolved_call"]["config_kwargs"])
        assert obj["resolved_call"]["config_kwargs"][name] == value_of(contract), slot


def test_close_works_on_the_legacy_trainer_shape(tmp_path):
    rc, out = _run(tmp_path, _receipt(trainer_cls=LegacyTrainer))
    assert rc == 0
    obj = json.loads(out.read_text(encoding="utf-8"))
    assert obj["resolved_call"]["trainer_kwarg_names"]["tokenizer"] == "tokenizer"
    assert obj["satisfied"] is True


# --------------------------------------------------------------------- STEP 3.6b: the REFUSAL form
def test_an_unsatisfiable_receipt_yields_the_refusal_form_with_nulls_and_the_first_key(tmp_path):
    rec = _receipt()
    rec["unsatisfiable"] = {"key": "max_prompt_length",
                            "message": "no home on the installed DPOConfig"}
    rec["resolved_call"] = None
    rc, out = _run(tmp_path, rec)
    assert rc == 0, "a refusal is an ARTIFACT, not an absence (D106 b)"
    obj = json.loads(out.read_text(encoding="utf-8"))

    assert obj["satisfied"] is False
    assert obj["training"] == {"library": {"name": None, "version": None}}
    assert obj["unsatisfiable_key"] == "max_prompt_length", "the FIRST bad key, verbatim"
    assert obj["unsatisfiable_message"] == "no home on the installed DPOConfig"
    assert "TRAIN session" in obj["blocks"]


# --------------------------------------------------------------------- STEP 3.6c: disclosure only
@pytest.mark.parametrize("bf16", [True, False])
def test_disclosure_is_copied_and_the_recipe_never_changes(tmp_path, bf16, contract):
    rec = _receipt()
    rec["env"]["bf16_supported"] = bf16
    rec["env"]["cuda_device_name"] = "Tesla A100-SXM" if bf16 else "Tesla T4"
    rc, out = _run(tmp_path, rec)
    assert rc == 0
    obj = json.loads(out.read_text(encoding="utf-8"))

    assert obj["disclosure"] == {"device_name": rec["env"]["cuda_device_name"],
                                 "is_bf16_supported": bf16,
                                 "recipe_changed": False}
    # a bf16-capable card is a DISCLOSURE, never a licence (D78)
    assert contract["training"]["precision"]["compute"] == "fp16"
    assert obj["resolved_call"]["config_kwargs"]["fp16"] is True


# ------------------------------------------------------------------------------- STEP 3: idempotency
def test_a_byte_identical_rebuild_is_a_no_op_and_a_differing_one_hard_fails(tmp_path, capsys):
    rc, out = _run(tmp_path, _receipt())
    assert rc == 0
    first = out.read_bytes()

    assert AB.main([str(tmp_path / "probe_receipt.json"), "--out", str(out)]) == 0
    assert "NO-OP" in capsys.readouterr().out
    assert out.read_bytes() == first

    moved = _receipt()
    moved["env"]["library"]["version"] = "9.9.9-different"
    with pytest.raises(SystemExit) as e:
        AB.main([str(_write(tmp_path, moved, "other.json")), "--out", str(out)])
    assert "REFUSING TO OVERWRITE" in str(e.value)
    assert out.read_bytes() == first, "a hard fail must leave the first answer byte-untouched"


# --------------------------------------------------------------------------- STEP 3: D97-safe bytes
def test_the_emitted_bytes_are_lf_sorted_and_newline_terminated(tmp_path):
    _rc, out = _run(tmp_path, _receipt())
    raw = out.read_bytes()
    assert b"\r\n" not in raw, "CRLF in a spec artifact is the D97 hazard"
    assert raw.endswith(b"\n")
    text = raw.decode("utf-8")
    assert text == json.dumps(json.loads(text), sort_keys=True, indent=2) + "\n"


# ------------------------------------------------------- STEP 4: the contract is never written to
def test_no_code_path_writes_to_the_frozen_contract():
    """The contract is READ everywhere and WRITTEN nowhere. A grep is the right shape here: this is
    a claim about the whole tree, not about one function."""
    target = "r3_train_contract_01.json"
    writers = re.compile(r"(open\(|write_text|write_bytes|Path\.write|shutil\.copy|json\.dump)")
    offenders = []
    for py in list((REPO / "scripts").rglob("*.py")) + list((REPO / "sft").rglob("*.py")):
        for i, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            if target in line and writers.search(line):
                offenders.append(f"{py.relative_to(REPO)}:{i}: {line.strip()}")
    assert offenders == [], (
        "docs/specs/r3_train_contract_01.json is byte-frozen and is never edited (D105 a, D106 a): "
        + "; ".join(offenders))


# ------------------------------------------------------------------- STEP 5: this unit pins NOTHING
def test_this_unit_pins_nothing_and_writes_no_artifact():
    import r3_cand_protocol as C
    from sft.eval import r3_p1_protocol as P

    assert P.frozen_drift() == [] and len(P.FROZEN_SHAS) == 6, "the P1-P4 registry is SIX since R3-3v pinned the kernel retarget spec (D118)"
    assert C.frozen_drift() == [] and len(C.FROZEN_SHAS) == 11, "the candidate registry stays at 11"
    # R3-3r RETIRED the third assertion here (`not AB.DEFAULT_OUT.exists()`). It asserted a TRANSIENT
    # repo state — that no receipt had landed yet — and R3-3r is the pre-registered unit whose whole
    # job is to falsify it. The INVARIANT it was reaching for is the two above, and they still hold:
    # running the builder on a REAL receipt pins NOTHING. Ratification is a separate, human gate.
