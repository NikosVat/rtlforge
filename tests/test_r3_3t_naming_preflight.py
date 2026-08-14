"""R3-3t-res2 naming-preflight tests -- pure Python, tmp_path stand-ins ONLY, ZERO new skips.

No test downloads anything, constructs a real tokenizer, or touches the network: every check runs
against hand-written JSON + a tiny hand-written kernel source in tmp_path. Covers each of N1..N4
SATISFIED and UNSATISFIED, the len+sha-only (never-embed-text) rule for N2, the `--require` exit-2
vs default exit-0 behaviour, and that the preflight's module-level imports are stdlib only.
"""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "r3_3t_naming_preflight.py"


def _load():
    spec = importlib.util.spec_from_file_location("r3_3t_naming_preflight", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load()

MODEL_ID = "acme/tok-7b"
REVISION = "deadbeefcafe0001deadbeefcafe0001deadbeef"
CT_TEXT = "CHAT-TEMPLATE-BODY-for-tests-only-1234567890"

KERNEL_OK = (
    "def _render(tokenizer, prompt):\n"
    "    return tokenizer.apply_chat_template("
    "[{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)\n"
)
KERNEL_BAD = (
    "def _render(tokenizer, prompt):\n"
    "    return '<|im_start|>user\\n' + prompt + '<|im_end|>'\n"  # hand-rolled, never calls the API
)


def _valid_naming(key="chat_template"):
    return {
        "unit": "R3-3t",
        "authored_by_operator": True,
        "chat_template": {
            "source_file": "sft/kaggle/kernel_r3.py",
            "source_key_or_symbol": key,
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


def _ctx(tmp_path, *, naming="VALID", key="chat_template", tconf="DEFAULT", snapshot=True,
         kernel=KERNEL_OK):
    d = tmp_path
    naming_file = d / "naming.json"
    if naming != "MISSING":
        _wj(naming_file, _valid_naming(key) if naming == "VALID" else naming)
    cand = d / "cand.json"
    _wj(cand, {"model_revision": REVISION})            # cand_env records NO base_model_id (D112 c)
    ident = d / "identity.json"
    _wj(ident, {"hf_repo_id": MODEL_ID, "base_model_locked": MODEL_ID, "model_revision": REVISION,
                "provenance": "test", "authored_by_operator": True, "schema": "r3_model_identity_01",
                "counts_nothing": True, "applies_no_bound": True, "pins_nothing": True})
    hub = d / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    if snapshot:
        snap = hub / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots" / REVISION
        snap.mkdir(parents=True, exist_ok=True)
        _wj(snap / "tokenizer_config.json",
            {"chat_template": CT_TEXT} if tconf == "DEFAULT" else tconf)
    kpath = d / "kernel_r3.py"
    kpath.write_text(kernel, encoding="utf-8")
    return MOD.PreflightCtx(naming_file=naming_file, model_identity=ident, cand_env=cand,
                            hf_cache_hub=hub, kernel_path=kpath)


def _board(ctx):
    return {name: (ok, msg) for name, ok, msg in MOD.run(ctx)}


# ---- all-clear ---------------------------------------------------------------------------------

def test_all_four_satisfied(tmp_path):
    b = _board(_ctx(tmp_path))
    assert all(b[n][0] for n in ("N1", "N2", "N3", "N4")), b
    # N2 reports len + sha256 and NEVER embeds the template text itself
    assert str(len(CT_TEXT)) in b["N2"][1]
    assert hashlib.sha256(CT_TEXT.encode("utf-8")).hexdigest()[:16] in b["N2"][1]
    assert CT_TEXT not in b["N2"][1]


# ---- N1 ----------------------------------------------------------------------------------------

def test_n1_unsatisfied_when_absent(tmp_path):
    ok, msg = _board(_ctx(tmp_path, naming="MISSING"))["N1"]
    assert ok is False and "ABSENT" in msg


def test_n1_unsatisfied_on_structural_violation(tmp_path):
    bad = _valid_naming()
    bad["chat_template"]["source_key_or_symbol"] = None   # a null answer field
    ok, msg = _board(_ctx(tmp_path, naming=bad))["N1"]
    assert ok is False and "source_key_or_symbol" in msg


# ---- N2 ----------------------------------------------------------------------------------------

def test_n2_unsatisfied_when_key_absent_in_tokenizer_config(tmp_path):
    ok, msg = _board(_ctx(tmp_path, tconf={"some_other_key": "x"}))["N2"]
    assert ok is False and "NOT present" in msg


def test_n2_unsatisfied_when_snapshot_missing(tmp_path):
    ok, msg = _board(_ctx(tmp_path, snapshot=False))["N2"]
    assert ok is False and "no local snapshot" in msg


def test_n2_unsatisfied_when_key_is_not_a_string(tmp_path):
    ok, msg = _board(_ctx(tmp_path, tconf={"chat_template": 123}))["N2"]
    assert ok is False and "not a string" in msg


# ---- N3 (the correspondence from the parse tree) -----------------------------------------------

def test_n3_satisfied_when_render_reaches_apply(tmp_path):
    ok, msg = _board(_ctx(tmp_path, kernel=KERNEL_OK))["N3"]
    assert ok is True and "apply_chat_template" in msg


def test_n3_unsatisfied_when_render_does_not_apply(tmp_path):
    ok, msg = _board(_ctx(tmp_path, kernel=KERNEL_BAD))["N3"]
    assert ok is False and "does not reach" in msg


# ---- N4 (the exact R3-3t-res defect) -----------------------------------------------------------

def test_n4_unsatisfied_on_carried_over_render_symbol(tmp_path):
    ok, msg = _board(_ctx(tmp_path, key="_render"))["N4"]
    assert ok is False and "_render" in msg


def test_n4_satisfied_on_real_key(tmp_path):
    ok, _ = _board(_ctx(tmp_path, key="chat_template"))["N4"]
    assert ok is True


# ---- --require vs default exit codes -----------------------------------------------------------

def test_require_exits_2_on_any_unsatisfied(monkeypatch):
    monkeypatch.setattr(MOD, "run", lambda ctx=None: [("N1", False, "forced")])
    with pytest.raises(SystemExit) as ei:
        MOD.main(["--require"])
    assert ei.value.code == 2


def test_default_exits_0_even_when_unsatisfied(monkeypatch):
    monkeypatch.setattr(MOD, "run", lambda ctx=None: [("N1", False, "forced")])
    assert MOD.main([]) is None   # no SystemExit on the default (board-only) path


# ---- discipline over the source ----------------------------------------------------------------

def test_toplevel_imports_are_stdlib_only():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    allowed = {"ast", "dataclasses", "hashlib", "importlib", "pathlib", "sys"}
    roots = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= allowed, f"non-stdlib top-level import(s): {sorted(roots - allowed)}"
    for banned in ("transformers", "torch", "trl"):
        assert banned not in roots, f"{banned} must not be a top-level import"


def test_run_is_idempotent_and_writes_nothing(tmp_path):
    ctx = _ctx(tmp_path)
    before = sorted(p.name for p in tmp_path.rglob("*"))
    assert MOD.run(ctx) == MOD.run(ctx)          # deterministic, order-stable
    after = sorted(p.name for p in tmp_path.rglob("*"))
    assert before == after                        # the preflight created no file
