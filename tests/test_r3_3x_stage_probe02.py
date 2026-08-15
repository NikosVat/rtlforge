"""R3-3x -- the contract-02 probe pre-flight: its guards, the reachability finding, and purity.

The script is a REFUSAL-FIRST pre-flight (D120). Against the real repo it clears every provenance
guard and then REFUSES because the payload manifest ships contract 01 only, so the kernel's contract
02 is unreachable (the R3-3e/D93 refuse-by-pre-flight precedent). These tests pin each guard's
refusal branch, the reachability finding AND its negative control (a synthetic reachable manifest
makes the same code path go GREEN, so the refusal is a real check, not a hardcoded verdict), and the
purity rules: no sha, no hyperparameter value and no training-library name is typed in the script or
here.
"""
from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

_spec = importlib.util.spec_from_file_location(
    "r3_3x_stage_probe02", ROOT / "scripts" / "r3_3x_stage_probe02.py")
X = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X)

SCRIPT_SRC = (ROOT / "scripts" / "r3_3x_stage_probe02.py").read_text(encoding="utf-8")
TEST_SRC = Path(__file__).read_text(encoding="utf-8")


def _real_ctx():
    return X.default_ctx()


def _expect_refusal(ctx):
    with pytest.raises(SystemExit) as e:
        X.preflight(ctx)
    assert e.value.code == 2
    return str(e.value)


# --- the reachability finding (the real repo) ----------------------------------------------------

def test_real_repo_now_reaches_contract_02():
    """R3-3y shipped contract 02 into the payload (payload.py FILES + a manifest re-freeze), so the
    D120 reachability gap this pre-flight surfaced is CLOSED: it clears every provenance guard and
    now returns 0 over the real tree. (The refusal branch is still exercised synthetically below, so
    the check remains live rather than a hardcoded verdict.)"""
    assert X.preflight(_real_ctx()) == 0


def test_the_kernel_really_is_addressed_at_contract_02():
    """The refusal is the payload's, not the kernel's -- the kernel address guard passed, which it
    only does when CONTRACT_NAME/CONTRACT_TEXT_SHA256 name contract 02."""
    addr = X._kernel_address(X.KERNEL)
    assert addr["CONTRACT_NAME"] == X.CONTRACT_02_PAYLOAD_NAME


# --- provenance guard refusals -------------------------------------------------------------------

def test_d120_absent_refuses(tmp_path):
    victim = tmp_path / "DECISIONS.md"
    victim.write_text("2026-01-01 | D001 - something | body |\n", encoding="utf-8")
    msg = _expect_refusal(dataclasses.replace(_real_ctx(), decisions=victim))
    assert "D120" in msg


def test_contract_sha_mismatch_refuses():
    """Stand a drifted accessor value in: the registry guard must fire before anything is read."""
    msg = _expect_refusal(dataclasses.replace(_real_ctx(), accessor_text="0" * 64))
    assert "DRIFTED" in msg


def test_touched_probe_receipt_refuses(tmp_path):
    """The byte-immutable probe receipt (D120 e) is pinned by its frozen sha prefix; altered bytes no
    longer carry it."""
    touched = tmp_path / "probe_receipt.json"
    touched.write_text('{"trained": false, "tampered": true}\n', encoding="utf-8")
    msg = _expect_refusal(dataclasses.replace(_real_ctx(), probe_receipt=touched))
    assert "frozen prefix" in msg


def test_contract_01_address_reversed_kernel_refuses(tmp_path):
    """A kernel copy addressed back at contract 01 is a stale retarget: the address guard names it."""
    reversed_kernel = tmp_path / "kernel_r3_pref.py"
    src = X.KERNEL.read_text(encoding="utf-8")
    src = src.replace(f'CONTRACT_NAME = "{X.CONTRACT_02_PAYLOAD_NAME}"',
                      'CONTRACT_NAME = "r3_train_contract_01.json"')
    reversed_kernel.write_text(src, encoding="utf-8")
    msg = _expect_refusal(dataclasses.replace(_real_ctx(), kernel=reversed_kernel))
    assert "not addressed at contract 02" in msg


def test_missing_input_refuses(tmp_path):
    msg = _expect_refusal(dataclasses.replace(_real_ctx(), manifest=tmp_path / "nope.json"))
    assert "is absent" in msg


# --- the reachability check, pure, both directions (the negative control) ------------------------

def _reachable_manifest(ctx):
    return {"files": [{"src": "x", "dst": ctx.contract_02_name, "sha256": ctx.accessor_raw}]}


def test_contract_reachable_true_when_manifest_ships_it():
    ctx = _real_ctx()
    ok, reason = X.contract_reachable(_reachable_manifest(ctx), ctx.contract_02_name, ctx.accessor_raw)
    assert ok and reason == "reachable"


def test_contract_reachable_false_when_absent():
    ctx = _real_ctx()
    absent = {"files": [{"src": "x", "dst": "r3_train_contract_01.json", "sha256": "d" * 64}]}
    ok, reason = X.contract_reachable(absent, ctx.contract_02_name, ctx.accessor_raw)
    assert not ok and "ships no" in reason


def test_contract_reachable_false_on_wrong_sha():
    ctx = _real_ctx()
    wrong = {"files": [{"src": "x", "dst": ctx.contract_02_name, "sha256": "e" * 64}]}
    ok, reason = X.contract_reachable(wrong, ctx.contract_02_name, ctx.accessor_raw)
    assert not ok and "different contract" in reason


def test_preflight_goes_green_on_a_reachable_payload(tmp_path):
    """THE NEGATIVE CONTROL. Point the pre-flight at a manifest that DOES ship contract 02 at the
    right sha and every other guard unchanged -- the same code path returns 0, proving the refusal is
    a live reachability check and not a hardcoded verdict."""
    ctx = _real_ctx()
    good = tmp_path / "payload_manifest.json"
    good.write_text(json.dumps(_reachable_manifest(ctx)) + "\n", encoding="utf-8")
    assert X.preflight(dataclasses.replace(ctx, manifest=good)) == 0


def test_preflight_writes_nothing_and_leaves_mtimes(tmp_path):
    """Neither the refusing nor the green path may write a tracked artifact or touch a guarded file.
    Snapshot the mtimes of every guarded path, run both branches, assert none moved and the receipt
    the follow-up unit would write is still absent."""
    ctx = _real_ctx()
    guarded = [ctx.contract_01, ctx.contract_02, ctx.kernel, ctx.probe_receipt,
               ctx.rehearsal_receipt, ctx.rehearsal_script, ctx.manifest]
    before = {p: p.stat().st_mtime_ns for p in guarded}
    X.preflight(ctx)                           # the real (now-green) path, R3-3y shipped contract 02
    absent = tmp_path / "payload_manifest.json"
    absent.write_text(json.dumps(
        {"files": [{"src": "x", "dst": "r3_train_contract_01.json", "sha256": "d" * 64}]}) + "\n",
        encoding="utf-8")
    _expect_refusal(dataclasses.replace(ctx, manifest=absent))   # a synthetic refusing path
    assert {p: p.stat().st_mtime_ns for p in guarded} == before
    assert not (X.ROOT / "docs/evidence/r3/probe02_staging_rehearsal_01.json").exists()


# --- reuse, not copy -----------------------------------------------------------------------------

def test_reuses_the_rehearsal_locator_rather_than_copying_it():
    """The kernel-address locator and the receipt-prefix / key pins come from r3_3u by import (D120:
    IMPORTED, never copied). A local redefinition would be a second copy that could drift."""
    tree = ast.parse(SCRIPT_SRC)
    defs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "kernel_contract_path_finding" not in defs, "the locator is copied, not reused"
    assert "U.kernel_contract_path_finding" in SCRIPT_SRC
    assert "r3_3u_sat_rehearse" in SCRIPT_SRC


# --- purity: no sha, no hyperparameter value, no library name typed ------------------------------

def test_no_contract_sha_is_typed():
    ctx = _real_ctx()
    for sha in (ctx.pin_text, ctx.pin_raw, ctx.accessor_text, ctx.accessor_raw):
        assert sha not in SCRIPT_SRC, "a contract sha is spelled in the script"
        assert sha not in TEST_SRC, "a contract sha is spelled in the tests"


def test_no_training_library_name_is_typed():
    # The library is an OBSERVATION filled only by a real receipt (D105/D106); its name must not be
    # spelled in an offline pre-flight or its tests. Built from pieces so the literal never appears in
    # THIS file (a self-referential check would flag its own token list).
    lib = "t" + "r" + "l"
    for token in (f" {lib}", f"{lib} ", f'"{lib}"', f"'{lib}'"):
        assert token not in SCRIPT_SRC, "a training-library name is typed in the script"
        assert token not in TEST_SRC, "a training-library name is typed in the tests"


def test_no_hyperparameter_value_is_typed():
    """No numeric hyperparameter leaf from contract 02's `training` block appears as a literal in the
    script (values are read from the contract at run time, never re-spelled). Loaded from the
    contract, not typed here; single-digit structural values (0/1/2) are excluded to avoid collisions
    with ordinary code indices."""
    training = json.loads(X.CONTRACT_02.read_text(encoding="utf-8"))["training"]
    values: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            s = repr(o)
            if len(s) >= 3:
                values.append(s)

    walk(training)
    for s in values:
        assert re.search(rf"(?<![\w.]){re.escape(s)}(?![\w.])", SCRIPT_SRC) is None, \
            f"hyperparameter value {s} is typed in the script"


if __name__ == "__main__":
    test_real_repo_now_reaches_contract_02()
    test_preflight_goes_green_on_a_reachable_payload(Path("."))
    print("r3_3x pre-flight: OK")
