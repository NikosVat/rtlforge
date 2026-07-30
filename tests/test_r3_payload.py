"""R3 STEP 2 — the R3 files ride the SAME hash-pinned payload machinery (reused, not forked).

Asserts the R3 candidate-sampling pool (r3_prompt_pool.jsonl) is in the shared manifest with
a matching sha256 + a pool_rows scalar, and that the REUSED kernel_r2f._preflight accepts a
good payload containing it and hard-fails a byte-flip. No GPU, no Kaggle. Docker unit gate.
"""
import json
import os
import shutil
import subprocess

import pytest

from sft.kaggle import kernel_r2f, payload

ROOT = payload.ROOT
SCRIPT = ROOT / "sft" / "kaggle" / "build_and_push.sh"


def _build(dst):
    if os.name == "posix" and shutil.which("bash"):
        subprocess.run(["bash", str(SCRIPT), "--dry-run", "--out", str(dst)],
                       check=True, cwd=str(ROOT))
    else:
        payload.build(dst)
    return dst


@pytest.fixture(scope="module")
def golden(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("golden") / "payload")


@pytest.fixture
def payload_input(golden, tmp_path):
    root = tmp_path / "input"
    ds = root / "rtlforge-sft-r3"
    shutil.copytree(golden, ds)
    return root, ds


def _pf(root, tmp_path):
    return kernel_r2f._preflight(input_root=str(root), working=str(tmp_path / "w"))


def test_pool_is_in_the_manifest_with_matching_hash(golden):
    m = json.loads((golden / "payload_manifest.json").read_text(encoding="utf-8"))
    entry = next((e for e in m["files"] if e["dst"] == "r3_prompt_pool.jsonl"), None)
    assert entry is not None, "r3_prompt_pool.jsonl missing from the shared manifest"
    p = golden / "r3_prompt_pool.jsonl"
    assert p.is_file() and payload.sha256(p) == entry["sha256"]
    assert m["scalars"]["pool_rows"] >= 1              # provenance scalar present
    assert m["unit"] == "R2f+R3"                       # combined payload, not a fork


def test_preflight_accepts_payload_with_pool(payload_input, tmp_path):
    root, ds = payload_input
    _dataset, info = _pf(root, tmp_path)
    assert (ds / "r3_prompt_pool.jsonl").is_file()
    assert "payload OK" in info["line"]


def test_byte_flip_in_pool_fails_hash(payload_input, tmp_path):
    root, ds = payload_input
    p = ds / "r3_prompt_pool.jsonl"
    data = bytearray(p.read_bytes())
    i = next(k for k in range(len(data)) if data[k] != 0x0A and (data[k] ^ 0x01) != 0x0A)
    data[i] ^= 0x01
    p.write_bytes(bytes(data))
    with pytest.raises(RuntimeError, match="HASH MISMATCH.*r3_prompt_pool.jsonl"):
        _pf(root, tmp_path)
