"""R3-3t-id model-identity tests -- pure Python, NO network, NO real tokenizer, ZERO new skips.

The absent cand_env.base_model_id (D111 b) is closed by an operator-authored declaration
docs/specs/r3_model_identity_01.json (D112). These tests cover the NEW validator and the repaired
R3 (a three-way agreement among contract 01 base_model_locked, cand_env model_revision, and the
declaration) plus the UNCHANGED R4 revision-SHA match, using hand-written tmp_path stand-ins with
the add_special observation injected -- nothing is downloaded and no tokenizer is constructed.
"""
import ast
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "r3_3t_resolve_open_items.py"
ENV_SCRIPT = ROOT / "scripts" / "r3_3t_env_prepare.py"
TEMPLATE = ROOT / "docs" / "specs" / "r3_model_identity_01.template.json"
DECISIONS = ROOT / "docs" / "DECISIONS.md"


def _load():
    spec = importlib.util.spec_from_file_location("r3_3t_resolve_open_items", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load()
CU = MOD._cu()

REPO_ID = "acme/base-7b"
LOCKED = "the-locked-slug"
REVISION = "deadbeefcafe0001deadbeefcafe0001deadbeef"
TVER = "9.9.9-test"
CT_TEXT = "CHAT-TEMPLATE-BODY-for-tests-only-0987654321"


def _good_decl():
    return {
        "hf_repo_id": REPO_ID,
        "base_model_locked": LOCKED,
        "model_revision": REVISION,
        "provenance": "kaggle kernel rtlforge-r3-2v-r3-cand run that produced cand_env at this rev",
        "authored_by_operator": True,
        "schema": "r3_model_identity_01",
        "counts_nothing": True,
        "applies_no_bound": True,
        "pins_nothing": True,
    }


def _valid_naming():
    return {
        "unit": "R3-3t",
        "authored_by_operator": True,
        "chat_template": {"source_file": "sft/kaggle/kernel_r3.py",
                          "source_key_or_symbol": "chat_template",
                          "applied_through": "kernel_r3._render -> apply_chat_template"},
        "add_special_tokens": {"value": True, "source_file": "tok.__call__",
                               "source_symbol": "add_special_tokens"},
        "resolves_only": ["measured_over.chat_template", "measured_over.add_special_tokens"],
    }


def _wj(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _ctx(tmp_path, *, decl="GOOD", c01_base=LOCKED, cand_rev=REVISION, snapshot_rev=REVISION,
         add_observed=True):
    d = tmp_path
    naming = d / "naming.json"
    _wj(naming, _valid_naming())
    ident = d / "identity.json"
    if decl is not None:
        _wj(ident, _good_decl() if decl == "GOOD" else decl)
    c01 = d / "c01.json"
    _wj(c01, {"training": {"base_model_locked": c01_base}})
    c02 = d / "c02.json"
    _wj(c02, {"dataset_prompt_budget": {"measured_over":
              {"chat_template": None, "add_special_tokens": None}}})
    cand = d / "cand.json"
    _wj(cand, {"model_revision": cand_rev})
    probe = d / "probe.json"
    _wj(probe, {"env": {"versions": {"transformers": TVER}}})
    hub = d / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    if snapshot_rev is not None:
        snap = MOD.snapshot_dir(hub, REPO_ID, snapshot_rev)
        snap.mkdir(parents=True, exist_ok=True)
        _wj(snap / "tokenizer_config.json", {"chat_template": CT_TEXT})
    return MOD.ResolveCtx(
        naming_file=naming, model_identity=ident, contract_01=c01, contract_02=c02, cand_env=cand,
        probe_receipt=probe, hf_cache_hub=hub, receipt_out=d / "receipt.json",
        observe_transformers_version=lambda: TVER,
        observe_python_version=lambda: "3.11.9",
        observe_add_special_default=lambda mid, sp: add_observed)


# ---- the template ships all-null and FAILS validation ------------------------------------------

def test_template_is_all_null_and_fails_validation():
    tpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    for k in MOD.IDENTITY_ANSWER_KEYS:
        assert tpl[k] is None, f"template answer field {k} must ship null"
    with pytest.raises(CU):
        MOD.validate_model_identity(tpl, REVISION, CU)


# ---- a filled good declaration CLEARS R3 (drives all the way to the written receipt) -----------

def test_good_declaration_clears_r3_and_writes_receipt(tmp_path):
    ctx = _ctx(tmp_path)
    blob = MOD.resolve_open_items(ctx)          # past R1..R5 + O1/O2 -> writes the receipt
    assert ctx.receipt_out.exists()
    r = json.loads(blob)
    assert r["model_id"] == REPO_ID and r["model_revision"] == REVISION


def test_good_declaration_validates_directly():
    MOD.validate_model_identity(_good_decl(), REVISION, CU)   # no raise


# ---- negative controls: each REFUSES ------------------------------------------------------------

def test_r3_refuses_when_slug_disagrees_with_contract01(tmp_path):
    ctx = _ctx(tmp_path, c01_base="a-different-locked-slug")
    with pytest.raises(CU) as ei:
        MOD.resolve_open_items(ctx)
    m = str(ei.value)
    assert "R3" in m and LOCKED in m and "a-different-locked-slug" in m
    assert not ctx.receipt_out.exists()


def test_validator_refuses_when_revision_disagrees_with_cand():
    with pytest.raises(CU) as ei:
        MOD.validate_model_identity(_good_decl(), "a-totally-different-revision", CU)
    assert "model_revision" in str(ei.value)


def test_validator_refuses_authored_false():
    bad = _good_decl()
    bad["authored_by_operator"] = False
    with pytest.raises(CU) as ei:
        MOD.validate_model_identity(bad, REVISION, CU)
    assert "authored_by_operator" in str(ei.value)


def test_validator_refuses_authored_absent():
    bad = _good_decl()
    del bad["authored_by_operator"]
    with pytest.raises(CU) as ei:
        MOD.validate_model_identity(bad, REVISION, CU)
    assert "authored_by_operator" in str(ei.value)


def test_validator_refuses_extra_key():
    bad = _good_decl()
    bad["surprise"] = 1
    with pytest.raises(CU) as ei:
        MOD.validate_model_identity(bad, REVISION, CU)
    assert "surprise" in str(ei.value)


def test_validator_refuses_bare_slug_repo_id():
    bad = _good_decl()
    bad["hf_repo_id"] = "qwen2-coder-7b"        # a bare slug, no <owner>/<name>
    with pytest.raises(CU) as ei:
        MOD.validate_model_identity(bad, REVISION, CU)
    assert "hf_repo_id" in str(ei.value)


def test_validator_refuses_revision_main():
    bad = _good_decl()
    bad["model_revision"] = "main"
    with pytest.raises(CU) as ei:
        MOD.validate_model_identity(bad, "main", CU)   # even if cand were 'main', a moving ref fails
    assert "main" in str(ei.value)


def test_r3_refuses_when_declaration_absent(tmp_path):
    ctx = _ctx(tmp_path, decl=None, snapshot_rev=None)
    with pytest.raises(CU) as ei:
        MOD.resolve_open_items(ctx)
    assert "model identity declaration absent" in str(ei.value)
    assert not ctx.receipt_out.exists()


# ---- R4 is UNCHANGED: the revision SHA is still the proof ---------------------------------------

def test_r4_refuses_with_no_snapshot_at_that_revision(tmp_path):
    ctx = _ctx(tmp_path, snapshot_rev=None)          # R3 clears, but no snapshot anywhere
    with pytest.raises(CU) as ei:
        MOD.resolve_open_items(ctx)
    m = str(ei.value)
    assert "R4" in m and REVISION in m
    assert not ctx.receipt_out.exists()


def test_r4_refuses_on_snapshot_at_different_revision(tmp_path):
    # a snapshot EXISTS for the repo id, but at the WRONG revision -> the SHA match still fails
    ctx = _ctx(tmp_path, snapshot_rev="0000badsha0000badsha0000badsha0000badsha")
    with pytest.raises(CU) as ei:
        MOD.resolve_open_items(ctx)
    m = str(ei.value)
    assert "R4" in m and REVISION in m and "0000badsha0000badsha0000badsha0000badsha" in m
    assert not ctx.receipt_out.exists()


# ---- no literal model id / name in the unit's resolution scripts (D112 a, grep-level) ----------

def test_no_literal_model_id_in_resolution_scripts():
    forbidden = ("Qwen", "qwen2.5", "coder-7b", "Coder-7B", "c03e6d358207")
    for script in (SCRIPT, ENV_SCRIPT):
        text = script.read_text(encoding="utf-8")
        for mark in forbidden:
            assert mark not in text, f"literal model id/name {mark!r} in {script.name}"


# ---- D112 is on the record and names the declaration path --------------------------------------

def test_decisions_carries_d112_naming_the_declaration():
    text = DECISIONS.read_text(encoding="utf-8")
    assert "D112" in text
    assert "docs/specs/r3_model_identity_01.json" in text


# ---- re stays lazy: not a top-level import (the imports test asserts the stdlib subset) ---------

def test_validate_uses_lazy_re_not_a_toplevel_import():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    roots = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert "re" not in roots, "re must be imported lazily inside validate_model_identity"
