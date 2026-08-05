"""Host regression tests for the R2f Kaggle payload packaging + fail-fast preflight.

Guards the R2e bug directly: the two R2f data files were left out of the pushed
payload and the GPU run died 60s into pip. These run with no GPU and no Kaggle —
the payload is assembled by the REAL build script (or the assembly function it
delegates to when bash is unavailable), and kernel_r2f._preflight is driven against
good and deliberately-broken payloads. Also in the docker unit gate (scripts/unit_gate.sh).
"""
import json
import shutil
import subprocess

import pytest

from conftest import resolve_bash  # the ONE explicit bash resolution (D62)
from sft.kaggle import kernel_r2f, payload

ROOT = payload.ROOT
SCRIPT = ROOT / "sft" / "kaggle" / "build_and_push.sh"


# R3-2t: NOT `shutil.which("bash")`. The old guard read "on a Windows host bash resolves to the WSL
# stub, so fall back" — true of PATH's bash, but Git Bash CAN run this script, so the fallback was
# hiding the real script on Windows rather than protecting it. Use the ONE explicit resolver (D62):
# named interpreter, known installs, then a function-test against this very script.
BASH = resolve_bash(SCRIPT)


def _build(dst):
    """Assemble the payload the operator's way: run the REAL build script end to end wherever a
    bash that can execute it exists (the docker gate and a Git-Bash Windows host both qualify).
    Only with NO usable bash does it fall back to the assembly function the script delegates to."""
    if BASH:
        subprocess.run([BASH, str(SCRIPT), "--dry-run", "--out", str(dst)],
                       check=True, cwd=str(ROOT))
    else:
        payload.build(dst)
    return dst


@pytest.fixture(scope="module")
def golden(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("golden") / "payload")


@pytest.fixture
def payload_input(golden, tmp_path):
    """A fresh /kaggle/input-shaped tree: <root>/<slug>/<payload files>."""
    root = tmp_path / "input"
    ds = root / "rtlforge-sft-r2f"
    shutil.copytree(golden, ds)
    return root, ds


def _pf(root, tmp_path):
    return kernel_r2f._preflight(input_root=str(root), working=str(tmp_path / "w"))


# --- packaging (the actual R2e regression) ---

def test_payload_includes_r2f_files(golden):
    assert (golden / "train_r2f.jsonl").is_file(), "train_r2f.jsonl missing from payload"
    assert (golden / "r2f_probe.jsonl").is_file(), "r2f_probe.jsonl missing from payload"


def test_every_manifest_file_present_and_hash_matches(golden):
    m = json.loads((golden / "payload_manifest.json").read_text(encoding="utf-8"))
    assert len(m["files"]) >= 13
    for e in m["files"]:
        p = golden / e["dst"]
        assert p.is_file(), f"manifest file absent: {e['dst']}"
        assert payload.sha256(p) == e["sha256"], f"hash drift for {e['dst']}"


# --- preflight accepts the good payload ---

def test_preflight_accepts_good_payload(payload_input, tmp_path):
    root, ds = payload_input
    dataset, info = _pf(root, tmp_path)
    assert dataset == str(ds)
    assert info["scalars"]["train_rows"] == 771
    assert "payload OK" in info["line"]
    assert (tmp_path / "w" / "r2f_preflight.json").is_file()  # traceable provenance


# --- preflight rejects, distinct message per failure mode ---

def test_missing_manifest_is_stale(payload_input, tmp_path):
    root, ds = payload_input
    (ds / "payload_manifest.json").unlink()
    with pytest.raises(RuntimeError, match="STALE DATASET"):
        _pf(root, tmp_path)


def test_missing_probe_file_is_incomplete(payload_input, tmp_path):
    root, ds = payload_input
    (ds / "r2f_probe.jsonl").unlink()
    with pytest.raises(RuntimeError, match="PAYLOAD INCOMPLETE.*r2f_probe.jsonl"):
        _pf(root, tmp_path)


def test_byte_flip_in_train_fails_hash(payload_input, tmp_path):
    root, ds = payload_input
    p = ds / "train_r2f.jsonl"
    data = bytearray(p.read_bytes())
    # flip a bit on a byte that cannot add/remove a newline, so row count is preserved
    # and the failure lands on the HASH check, not the row-count check.
    i = next(k for k in range(len(data)) if data[k] != 0x0A and (data[k] ^ 0x01) != 0x0A)
    data[i] ^= 0x01
    p.write_bytes(bytes(data))
    with pytest.raises(RuntimeError, match="HASH MISMATCH.*train_r2f.jsonl"):
        _pf(root, tmp_path)


def test_truncated_by_one_row_fails_count(payload_input, tmp_path):
    root, ds = payload_input
    p = ds / "train_r2f.jsonl"
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ROW COUNT MISMATCH.*train_r2f.jsonl"):
        _pf(root, tmp_path)


def test_two_requirements_is_ambiguous(payload_input, tmp_path):
    root, ds = payload_input
    other = root / "stale-r2e"
    other.mkdir()
    (other / "requirements-train.txt").write_text("stale", encoding="utf-8")
    with pytest.raises(RuntimeError, match="AMBIGUOUS DATASET"):
        _pf(root, tmp_path)


# --- ordering: preflight gates pip/network (the 60s the R2e run wasted) ---

def test_preflight_runs_before_pip(monkeypatch):
    calls = []
    monkeypatch.setattr(kernel_r2f, "_pip_install_lock", lambda *a, **k: calls.append("pip"))

    def _boom(*a, **k):
        raise RuntimeError("stale payload")
    monkeypatch.setattr(kernel_r2f, "_preflight", _boom)
    with pytest.raises(RuntimeError, match="stale payload"):
        kernel_r2f.main()
    assert calls == [], "pip/network must not be reached when preflight fails"
