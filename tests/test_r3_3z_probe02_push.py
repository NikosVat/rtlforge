"""R3-3z -- the contract-02 probe PUSH tool and the operator PRESERVE tool.

No network, no docker, no new host_only site, no new skip. The only path that would touch Kaggle is
`push`'s real push, and every test here either injects a fake pusher or exercises the offline
staging (skipif no bash, exactly as tests/test_push_guard.py does -- not a NEW skip class).

Covers: rehearse green over the real repo (writes nothing); the refusal branches (kernel address
reversed to contract 01, PROBE semantics unlocatable, PREF check failing, destination collision);
push NO-OP on an equal manifest sha and REFUSAL on a differing one, the network faked; preserve
refusing on the R3-3r sha, a differing-bytes collision and non-JSON; preserve naming the destination
from the sha of the bytes (property-checked); validate IMPORTED not reimplemented; and the purity
greps (no contract-02 sha literal, no hyperparameter literal, no writes on a refusal path).
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from conftest import NO_BASH_REASON, resolve_bash  # the ONE bash resolver (D62)
from sft.kaggle import payload  # assemble a real payload dir for the staged-bytes assertions


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Z = _load("r3_3z_push_probe02", "scripts/r3_3z_push_probe02.py")
PRE = _load("r3_3z_preserve_probe02", "scripts/r3_3z_preserve_probe02.py")

PUSH_SRC = (ROOT / "scripts/r3_3z_push_probe02.py").read_text(encoding="utf-8")
PRESERVE_SRC = (ROOT / "scripts/r3_3z_preserve_probe02.py").read_text(encoding="utf-8")

BASH = resolve_bash(ROOT / "sft/kaggle/build_and_push.sh")


# ---- helpers ------------------------------------------------------------------------------------

def _accessor_text():
    return Z.X.default_ctx().accessor_text


def _staged_kernel(dirpath, address="02"):
    """A staged kernel copy, addressed at contract 02 (verbatim) or reversed to contract 01. The
    contract-01 sha is COMPUTED, never typed."""
    src = Z.KERNEL.read_text(encoding="utf-8")
    if address == "01":
        src = re.sub(r'(?m)^CONTRACT_NAME = ".*"$',
                     'CONTRACT_NAME = "r3_train_contract_01.json"', src)
        sha01 = Z.X._sha_text(Z.CONTRACT_01)
        src = re.sub(r'(?m)^CONTRACT_TEXT_SHA256 = ".*"$',
                     f'CONTRACT_TEXT_SHA256 = "{sha01}"', src)
    (dirpath / Z.KERNEL.name).write_text(src, encoding="utf-8")


def _synthetic_receipt(**over) -> bytes:
    r = {"contract": {"name": "r3_train_contract_02.json", "text_sha256": "d" * 64},
         "resolved_call": None, "env": {"library": {"name": None, "version": None}},
         "trained": False, "path": "probe"}
    r.update(over)
    return (json.dumps(r, sort_keys=True) + "\n").encode("utf-8")


# ---- rehearse green over the real repo, writes nothing ------------------------------------------

@pytest.mark.skipif(BASH is None, reason=NO_BASH_REASON)
def test_rehearse_green_over_real_repo_writes_nothing():
    evid = ROOT / "docs/evidence/r3"
    before = {p.name for p in evid.iterdir()}
    sha = Z.rehearse()
    assert re.fullmatch(r"[0-9a-f]{64}", sha), "rehearse must return the staged manifest sha"
    assert {p.name for p in evid.iterdir()} == before, "rehearse wrote a file -- it must write nothing"
    assert not Z.PUSH_RECEIPT.exists(), "rehearse must not create the push receipt"


# ---- staged-bytes assertions: green, then kernel-address-reversed refuses ------------------------

def test_assert_staged_bytes_green_over_a_real_payload(tmp_path):
    out = tmp_path / "out"
    payload.build(out)
    stage = tmp_path / "stage"
    stage.mkdir()
    _staged_kernel(stage, address="02")
    sha = Z.assert_staged_bytes(stage, out, _accessor_text(), Z.CONTRACT_02_PAYLOAD_NAME)
    assert sha == Z.X._sha_raw(out / "payload_manifest.json")


def test_kernel_address_reversed_to_contract_01_refuses(tmp_path):
    out = tmp_path / "out"
    payload.build(out)
    stage = tmp_path / "stage"
    stage.mkdir()
    _staged_kernel(stage, address="01")   # reversed to contract 01
    with pytest.raises(Z.Refusal) as ei:
        Z.assert_staged_bytes(stage, out, _accessor_text(), Z.CONTRACT_02_PAYLOAD_NAME)
    assert "not addressed at contract 02" in str(ei.value)


# ---- PROBE semantics unlocatable refuses --------------------------------------------------------

def test_probe_semantics_unlocatable_is_refused(tmp_path):
    # a kernel copy with the `if PROBE:` branch removed cannot be confirmed observe-only.
    src = Z.KERNEL.read_text(encoding="utf-8").replace("if PROBE:", "if False:  # PROBE removed")
    k = tmp_path / "kernel_r3_pref.py"
    k.write_text(src, encoding="utf-8")
    ok, detail = Z.kernel_probe_semantics(k)
    assert not ok and "OBSERVE path" in detail


def test_probe_semantics_default_flipped_is_refused(tmp_path):
    src = Z.KERNEL.read_text(encoding="utf-8").replace(
        "PROBE = True   # PROBE_FLAG_LINE", "PROBE = False   # PROBE_FLAG_LINE", 1)
    k = tmp_path / "kernel_r3_pref.py"
    k.write_text(src, encoding="utf-8")
    ok, detail = Z.kernel_probe_semantics(k)
    assert not ok and "safe side is not the default" in detail


def test_rehearse_refuses_when_probe_semantics_fail(monkeypatch):
    # X.preflight (step 1) is real-green; force step 2 to fail and rehearse must refuse.
    monkeypatch.setattr(Z, "kernel_probe_semantics", lambda p: (False, "unlocatable OBSERVE path"))
    with pytest.raises(Z.Refusal):
        Z.rehearse(runner=lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))


# ---- PREF check failing (staging rc != 0) refuses -----------------------------------------------

def test_pref_check_failing_refuses(monkeypatch):
    monkeypatch.setattr(Z, "kernel_probe_semantics", lambda p: (True, "ok"))
    monkeypatch.setattr(Z, "sh_probe_semantics", lambda p: (True, "ok"))
    fail = SimpleNamespace(returncode=3, stdout="", stderr="[stage] PREF=1 needs r3_train_contract_02.json")
    with pytest.raises(Z.Refusal) as ei:
        Z.rehearse(runner=lambda stage, out, push: fail)
    assert "rc=3" in str(ei.value)


# ---- destination-naming collision refuses -------------------------------------------------------

def test_destination_collision_refuses(tmp_path):
    evid = tmp_path / "evid"
    evid.mkdir()
    (evid / f"probe_receipt_02_{'a' * 12}.json").write_text("{}", encoding="utf-8")
    with pytest.raises(Z.Refusal) as ei:
        Z.assert_dest_naming_clear(evid=evid)
    assert "already holds preserved probe-02 receipt" in str(ei.value)


def test_naming_rule_cannot_collide_with_immutable_receipt_or_r3_3g():
    # probe_receipt_15388122.json does not match the rule; the R3-3g dir is a different directory.
    assert Z.PROBE_RECEIPT_02_RE.match(Z.IMMUTABLE_RECEIPT.name) is None
    assert Z.EVID.resolve() != Z.R3_3G_PULLBACK_DIR.resolve()
    Z.assert_dest_naming_clear()  # the real evid is clear -> no raise


# ---- push: NO-OP on equal manifest sha, REFUSAL on a differing one (network faked) ----------------

def _no_touch_pusher(*a, **k):
    raise AssertionError("the pusher must NOT be invoked on an idempotence short-circuit")


def test_push_no_op_on_equal_sha(tmp_path, capsys):
    receipt = tmp_path / "probe02_push_receipt.json"
    receipt.write_text(json.dumps({"payload_manifest_sha256": "s" * 64}), encoding="utf-8")
    rc = Z.push(pusher=_no_touch_pusher, receipt_path=receipt,
                rehearse_fn=lambda runner=None: "s" * 64)
    assert rc == 0
    assert "PUSH: NO-OP" in capsys.readouterr().out
    assert json.loads(receipt.read_text())["payload_manifest_sha256"] == "s" * 64  # unchanged


def test_push_refuses_on_differing_sha(tmp_path):
    receipt = tmp_path / "probe02_push_receipt.json"
    receipt.write_text(json.dumps({"payload_manifest_sha256": "b" * 64}), encoding="utf-8")
    with pytest.raises(Z.Refusal) as ei:
        Z.push(pusher=_no_touch_pusher, receipt_path=receipt,
               rehearse_fn=lambda runner=None: "a" * 64)
    assert "silently" in str(ei.value)
    # no write on the refusal path: the receipt still holds the ORIGINAL sha
    assert json.loads(receipt.read_text())["payload_manifest_sha256"] == "b" * 64


def test_push_writes_receipt_only_on_confirmed_readback(tmp_path):
    receipt = tmp_path / "probe02_push_receipt.json"
    sha = "e" * 64
    good = SimpleNamespace(
        returncode=0,
        stdout=("staged kernel_r3_pref.py -> /x (kernel nvatopoulos/rtlforge-r3-3p-r3-pref)\n"
                "[push] readback OK: Kaggle holds " + "f" * 64 + " (LF-normalized)\n"),
        stderr="")
    rc = Z.push(pusher=lambda stage, out, push: good, receipt_path=receipt,
                rehearse_fn=lambda runner=None: sha)
    assert rc == 0
    body = json.loads(receipt.read_text())
    assert body == {
        "slug": "nvatopoulos/rtlforge-r3-3p-r3-pref",
        "kernel_version": "f" * 64,
        "payload_manifest_sha256": sha,
        "contract_02_text_sha256": _accessor_text(),
        "pushed_at_utc": body["pushed_at_utc"],  # a timestamp, checked for shape below
        "trained": False,
        "probe": True,
    }
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", body["pushed_at_utc"])


def test_push_fails_loud_and_writes_no_receipt_without_readback(tmp_path):
    receipt = tmp_path / "probe02_push_receipt.json"
    no_readback = SimpleNamespace(returncode=0, stdout="staged (kernel nvatopoulos/x)\n", stderr="")
    with pytest.raises(SystemExit):
        Z.push(pusher=lambda stage, out, push: no_readback, receipt_path=receipt,
               rehearse_fn=lambda runner=None: "a" * 64)
    assert not receipt.exists()


def test_push_fails_loud_on_push_error(tmp_path):
    receipt = tmp_path / "probe02_push_receipt.json"
    err = SimpleNamespace(returncode=127, stdout="", stderr="[push] FAILED (exit 127): kaggle ...")
    with pytest.raises(SystemExit) as ei:
        Z.push(pusher=lambda stage, out, push: err, receipt_path=receipt,
               rehearse_fn=lambda runner=None: "a" * 64)
    assert ei.value.code == 127
    assert not receipt.exists()


# ---- preserve: refusals, and the sha-named destination ------------------------------------------

def test_preserve_refuses_on_the_r3_3r_sha(tmp_path):
    pulled = tmp_path / "pulled.json"
    pulled.write_bytes(Z.IMMUTABLE_RECEIPT.read_bytes())   # a re-pull of the OLD run
    evid = tmp_path / "evid"
    evid.mkdir()
    with pytest.raises(PRE.Refusal) as ei:
        PRE.preserve(pulled, evid=evid)
    assert "byte-immutable R3-3r receipt" in str(ei.value)
    assert list(evid.iterdir()) == []   # no write on the refusal path


def test_preserve_refuses_on_non_json(tmp_path):
    pulled = tmp_path / "pulled.json"
    pulled.write_bytes(b"\x00\x01 not json {")
    evid = tmp_path / "evid"
    evid.mkdir()
    with pytest.raises(PRE.Refusal) as ei:
        PRE.preserve(pulled, evid=evid)
    assert "not JSON" in str(ei.value)
    assert list(evid.iterdir()) == []


def test_preserve_refuses_on_differing_bytes_collision(tmp_path):
    raw = _synthetic_receipt(run_id="new")
    sha12 = hashlib.sha256(raw).hexdigest()[:12]
    evid = tmp_path / "evid"
    evid.mkdir()
    (evid / f"probe_receipt_02_{sha12}.json").write_bytes(b'{"different":"bytes"}')
    pulled = tmp_path / "pulled.json"
    pulled.write_bytes(raw)
    with pytest.raises(PRE.Refusal) as ei:
        PRE.preserve(pulled, evid=evid)
    assert "already exists with DIFFERENT bytes" in str(ei.value)


def test_preserve_names_destination_from_sha_of_bytes(tmp_path):
    evid = tmp_path / "evid"
    evid.mkdir()
    for i in range(3):
        raw = _synthetic_receipt(run_id=f"probe-{i}")
        pulled = tmp_path / f"pulled_{i}.json"
        pulled.write_bytes(raw)
        dest = PRE.preserve(pulled, evid=evid)
        assert dest.name == f"probe_receipt_02_{hashlib.sha256(raw).hexdigest()[:12]}.json"
        assert dest.read_bytes() == raw           # verbatim
    # idempotent re-preserve of identical bytes is a NO-OP, not a rewrite
    raw = _synthetic_receipt(run_id="probe-0")
    pulled = tmp_path / "again.json"
    pulled.write_bytes(raw)
    assert PRE.preserve(pulled, evid=evid).read_bytes() == raw


# ---- validate is IMPORTED, not reimplemented ----------------------------------------------------

def test_preserve_imports_validate_and_does_not_reimplement_it():
    tree = ast.parse(PRESERVE_SRC)
    assert not any(isinstance(n, ast.FunctionDef) and n.name == "validate"
                   for n in ast.walk(tree)), "preserve reimplements validate() -- it must IMPORT it"
    assert "RP.validate(" in PRESERVE_SRC, "preserve does not call the imported validator"
    assert "r3_pref_probe" in PRESERVE_SRC


# ---- purity: no contract-02 sha literal, no hyperparameter literal, stdlib-only module imports ---

def test_no_contract_02_sha_literal():
    ctx = Z.X.default_ctx()
    for sha in (ctx.accessor_text, ctx.accessor_raw):
        for label, src in (("push", PUSH_SRC), ("preserve", PRESERVE_SRC)):
            assert sha not in src, f"{label} spells the contract-02 sha as a literal"


def test_no_hyperparameter_literal():
    # distinctive contract-02 recipe values -- none may be spelled in either tool.
    denylist = {"sigmoid", "cosine", "1536", "5e-05", "qwen2.5-coder-7b"}
    for label, src in (("push", PUSH_SRC), ("preserve", PRESERVE_SRC)):
        hits = {v for v in denylist if v in src}
        assert not hits, f"{label} spells hyperparameter literal(s): {hits}"


_TRAINING_LIBS = {"t" + "r" + "l", "transformers", "torch", "peft", "accelerate",
                  "bitsandbytes", "datasets"}


def _module_level_imports(src: str) -> set:
    names = set()
    for node in ast.parse(src).body:   # module level only
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_module_level_imports_are_stdlib_only():
    for label, src in (("push", PUSH_SRC), ("preserve", PRESERVE_SRC)):
        assert not (_module_level_imports(src) & _TRAINING_LIBS), \
            f"{label} imports a training library at module level"


if __name__ == "__main__":
    import subprocess
    raise SystemExit(subprocess.call(["python", "-m", "pytest", "-q", __file__]))
