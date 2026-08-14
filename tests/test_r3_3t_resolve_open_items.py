"""R3-3t-obs open-items resolver tests -- pure Python, ZERO new skips.

Every test uses hand-written stand-ins in tmp_path; NO test downloads anything or constructs a real
tokenizer (the add_special_tokens observation is injected as a fake). Five refusal tests (one per
R1..R5) each assert the refusal NAMES the failing fact; one O2-contradiction test; one all-clear +
byte-identical-rebuild (+ differing-rebuild hard-fail) test; one top-level-imports-stdlib test; one
no-literal-answers test; one both-contracts-read-only test.
"""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "r3_3t_resolve_open_items.py"


def _load():
    spec = importlib.util.spec_from_file_location("r3_3t_resolve_open_items", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load()
CU = MOD._cu()   # the EXISTING ContractUnsatisfiable, reused

MODEL_ID = "acme/tok-7b"
REVISION = "deadbeefcafe0001deadbeefcafe0001deadbeef"
TVER = "9.9.9-test"
CT_TEXT = "CHAT-TEMPLATE-BODY-for-tests-only-1234567890"


def _valid_naming():
    return {
        "unit": "R3-3t",
        "authored_by_operator": True,
        "chat_template": {
            "source_file": "sft/kaggle/kernel_r3.py",
            "source_key_or_symbol": "chat_template",
            "applied_through": "sft.kaggle.kernel_r3._render -> apply_chat_template",
        },
        "add_special_tokens": {
            "value": True,
            "source_file": "transformers PreTrainedTokenizerBase.__call__",
            "source_symbol": "add_special_tokens",
        },
        "resolves_only": ["measured_over.chat_template", "measured_over.add_special_tokens"],
    }


def _wj(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _setup(tmp_path, *, naming="VALID", c02_measured=(None, None), cand_model_id=MODEL_ID,
           cand_revision=REVISION, contract01_base=MODEL_ID, snapshot_rev=REVISION, tconf="DEFAULT",
           tver_observed=TVER, tver_receipt=TVER, add_observed=True, python_observed="3.11.9"):
    d = tmp_path
    naming_file = d / "naming.json"
    if naming != "MISSING":
        _wj(naming_file, _valid_naming() if naming == "VALID" else naming)
    c01 = d / "c01.json"
    _wj(c01, {"training": {"base_model_locked": contract01_base}})
    c02 = d / "c02.json"
    _wj(c02, {"dataset_prompt_budget": {"measured_over":
              {"chat_template": c02_measured[0], "add_special_tokens": c02_measured[1]}}})
    cand = d / "cand.json"
    _wj(cand, {"model_revision": cand_revision})   # cand_env records NO base_model_id (D112 c)
    ident = d / "identity.json"                     # the operator's model-identity declaration
    _wj(ident, {"hf_repo_id": cand_model_id, "base_model_locked": cand_model_id,
                "model_revision": cand_revision, "provenance": "test-provenance",
                "authored_by_operator": True, "schema": "r3_model_identity_01",
                "counts_nothing": True, "applies_no_bound": True, "pins_nothing": True})
    probe = d / "probe.json"
    _wj(probe, {"env": {"versions": {"transformers": tver_receipt}}})
    hub = d / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    if snapshot_rev is not None:
        snap = hub / ("models--" + cand_model_id.replace("/", "--")) / "snapshots" / snapshot_rev
        snap.mkdir(parents=True, exist_ok=True)
        _wj(snap / "tokenizer_config.json",
            {"chat_template": CT_TEXT} if tconf == "DEFAULT" else tconf)
    return MOD.ResolveCtx(
        naming_file=naming_file, model_identity=ident, contract_01=c01, contract_02=c02,
        cand_env=cand, probe_receipt=probe, hf_cache_hub=hub, receipt_out=d / "receipt.json",
        observe_transformers_version=lambda: tver_observed,
        observe_python_version=lambda: python_observed,
        observe_add_special_default=lambda mid, sp: add_observed,
    )


# ---- five refusal tests, one per gate, each naming the failing fact -------------------------------

def test_r1_refuses_when_naming_file_absent(tmp_path):
    ctx = _setup(tmp_path, naming="MISSING")
    with pytest.raises(CU) as ei:
        MOD.resolve_open_items(ctx)
    m = str(ei.value)
    assert "R1" in m and "naming.json" in m
    assert not ctx.receipt_out.exists()


def test_r1_refuses_on_structural_violation(tmp_path):
    bad = _valid_naming()
    bad["chat_template"]["source_key_or_symbol"] = None   # a null answer field
    ctx = _setup(tmp_path, naming=bad)
    with pytest.raises(CU) as ei:
        MOD.resolve_open_items(ctx)
    assert "source_key_or_symbol" in str(ei.value)
    assert not ctx.receipt_out.exists()


def test_r2_refuses_when_open_items_already_resolved(tmp_path):
    ctx = _setup(tmp_path, c02_measured=("already-a-template", None))
    with pytest.raises(CU) as ei:
        MOD.resolve_open_items(ctx)
    m = str(ei.value)
    assert "R2" in m and "already-a-template" in m
    assert not ctx.receipt_out.exists()


def test_r3_refuses_on_model_id_mismatch(tmp_path):
    ctx = _setup(tmp_path, cand_model_id="wrong/model", contract01_base="acme/tok-7b",
                 snapshot_rev=None)
    with pytest.raises(CU) as ei:
        MOD.resolve_open_items(ctx)
    m = str(ei.value)
    assert "R3" in m and "wrong/model" in m and "acme/tok-7b" in m
    assert not ctx.receipt_out.exists()


def test_r4_refuses_on_revision_mismatch(tmp_path):
    ctx = _setup(tmp_path, snapshot_rev="some-other-revision-0000")
    with pytest.raises(CU) as ei:
        MOD.resolve_open_items(ctx)
    m = str(ei.value)
    assert "R4" in m and REVISION in m                # expected revision named
    assert "some-other-revision-0000" in m            # what was actually found
    assert not ctx.receipt_out.exists()


def test_r5_refuses_on_transformers_version_mismatch(tmp_path):
    ctx = _setup(tmp_path, tver_observed="0.0.0-other", tver_receipt=TVER)
    with pytest.raises(CU) as ei:
        MOD.resolve_open_items(ctx)
    m = str(ei.value)
    assert "R5" in m and "0.0.0-other" in m and TVER in m
    assert not ctx.receipt_out.exists()


# ---- O2 contradiction --------------------------------------------------------------------------

def test_o2_contradiction_refuses_and_writes_nothing(tmp_path):
    ctx = _setup(tmp_path, add_observed=False)   # declared True, observed False
    with pytest.raises(CU) as ei:
        MOD.resolve_open_items(ctx)
    m = str(ei.value)
    assert "O2" in m and "True" in m and "False" in m
    assert not ctx.receipt_out.exists()


# ---- all-clear + idempotency -------------------------------------------------------------------

def test_all_clear_writes_receipt_byte_identical_rebuild(tmp_path):
    ctx = _setup(tmp_path)
    blob1 = MOD.resolve_open_items(ctx)
    assert ctx.receipt_out.exists()
    b1 = ctx.receipt_out.read_bytes()
    assert b1.endswith(b"}\n") and b"\r\n" not in b1        # LF, no CRLF
    # a second run rebuilds BYTE-IDENTICALLY (no-op)
    blob2 = MOD.resolve_open_items(ctx)
    assert blob1 == blob2 and ctx.receipt_out.read_bytes() == b1
    r = json.loads(b1)
    assert set(r) == {
        "add_special_tokens_declared", "add_special_tokens_observed", "applies_no_bound",
        "chat_template_key", "chat_template_len", "chat_template_sha256", "contract_02_sha256",
        "counts_nothing", "model_id", "model_revision", "naming_file_sha256", "pins_nothing",
        "python_version_observed", "snapshot_path_relative_to_cache",
        "transformers_version_expected", "transformers_version_observed", "unit"}
    assert r["counts_nothing"] is True and r["applies_no_bound"] is True and r["pins_nothing"] is True
    assert r["unit"] == "R3-3t" and r["model_id"] == MODEL_ID and r["model_revision"] == REVISION
    assert r["chat_template_len"] == len(CT_TEXT)
    assert r["chat_template_sha256"] == hashlib.sha256(CT_TEXT.encode("utf-8")).hexdigest()
    assert CT_TEXT not in b1.decode("utf-8")                # the text itself is NEVER embedded
    assert r["snapshot_path_relative_to_cache"].endswith("snapshots/" + REVISION)
    # a DIFFERING rebuild is a HARD FAIL
    ctx.receipt_out.write_bytes(b1 + b"tampered")
    with pytest.raises(RuntimeError):
        MOD.resolve_open_items(ctx)


# ---- provenance/discipline over the source -----------------------------------------------------

def test_toplevel_imports_are_stdlib_only():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    allowed = {"dataclasses", "hashlib", "json", "pathlib", "sys"}
    roots = set()
    for node in tree.body:   # MODULE-LEVEL import nodes ONLY
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= allowed, f"non-stdlib top-level import(s): {sorted(roots - allowed)}"
    for banned in ("transformers", "torch", "trl", "inspect", "sft"):
        assert banned not in roots, f"{banned} must not be a top-level import"


def test_no_literal_chat_template_or_add_special_bool():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for mark in ("{%", "{{", "<|im_start|>", "<|im_end|>"):
                assert mark not in node.value, \
                    f"chat-template-like literal at line {node.lineno}: {node.value[:40]!r}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if (isinstance(k, ast.Constant) and isinstance(k.value, str)
                        and "add_special" in k.value):
                    assert not (isinstance(v, ast.Constant) and isinstance(v.value, bool)), \
                        f"literal bool under an add_special key at line {node.lineno}"
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, bool):
            for tgt in node.targets:
                name = getattr(tgt, "id", "") or getattr(tgt, "attr", "")
                assert "add_special" not in name, \
                    f"literal bool assigned to an add_special name at line {node.lineno}"


def test_neither_contract_is_opened_for_writing(tmp_path):
    """Drive a run that READS both real contracts (R2 reads 02, R3 reads 01) then refuses at R4,
    and prove both contract mtimes are unchanged -- the resolver opens them mode 'r' only."""
    c01, c02 = MOD.CONTRACT_01, MOD.CONTRACT_02
    before = (c01.stat().st_mtime_ns, c02.stat().st_mtime_ns)
    base = json.loads(c01.read_text(encoding="utf-8"))["training"]["base_model_locked"]
    naming = tmp_path / "naming.json"
    naming.write_text(json.dumps(_valid_naming()), encoding="utf-8")
    cand = tmp_path / "cand.json"
    cand.write_text(json.dumps({"model_revision": "deadbeef"}), encoding="utf-8")
    ident = tmp_path / "identity.json"
    ident.write_text(json.dumps({
        "hf_repo_id": "acme/tok-7b", "base_model_locked": base, "model_revision": "deadbeef",
        "provenance": "test", "authored_by_operator": True, "schema": "r3_model_identity_01",
        "counts_nothing": True, "applies_no_bound": True, "pins_nothing": True}), encoding="utf-8")
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps({"env": {"versions": {"transformers": TVER}}}), encoding="utf-8")
    hub = tmp_path / "hub"
    hub.mkdir()
    ctx = MOD.ResolveCtx(
        naming_file=naming, model_identity=ident, contract_01=c01, contract_02=c02, cand_env=cand,
        probe_receipt=probe, hf_cache_hub=hub, receipt_out=tmp_path / "r.json",
        observe_transformers_version=lambda: TVER, observe_python_version=lambda: "3.11.9",
        observe_add_special_default=lambda mid, sp: True)
    with pytest.raises(CU) as ei:
        MOD.resolve_open_items(ctx)
    assert "R4" in str(ei.value)   # reached R4 => both contracts were read
    after = (c01.stat().st_mtime_ns, c02.stat().st_mtime_ns)
    assert before == after, "a contract mtime changed across a resolver run"
    assert not (tmp_path / "r.json").exists()
