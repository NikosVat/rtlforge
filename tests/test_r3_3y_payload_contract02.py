"""R3-3y -- contract 02 ships in the payload, closing the R3-3x/D120 reachability gap.

The retarget (R3-3w) moved kernel_r3_pref to read r3_train_contract_02.json BY NAME from the pushed
payload, but payload.py FILES + payload_manifest.json still shipped contract 01 ONLY, so a probe
pushed today would die on the GPU at read_contract. This unit adds contract 02 to the payload and
moves the PREF presence check to require it. These tests pin:

  * FILES carries the exact (src, dst) pair for contract 02, contract 01 still present (module
    IMPORTED -- never a regex over source text, which would move with a formatting change);
  * the manifest entry for contract 02 carries the sha256 of the contract bytes ON DISK
    (re-derived, never a literal) and the manifest is already in sync with the repo, so a re-freeze
    is a NO-OP;
  * the PREF payload-presence check in build_and_push.sh names BOTH contracts;
  * reachability still REFUSES for a manifest lacking contract 02 -- reusing r3_3x's pure predicate
    BY IMPORT, so the check that goes green here is the same one that refused in R3-3x;
  * FILES has no duplicate destination name (the collision guard S1 asserts before the write);
  * purity: neither this module nor the payload module imports a training library at module level.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sft.kaggle import payload  # the module under test, IMPORTED -- FILES read off the object

# Reuse the R3-3x pre-flight's PURE reachability predicate by import (D120: reused, never copied).
_spec = importlib.util.spec_from_file_location(
    "r3_3x_stage_probe02", ROOT / "scripts" / "r3_3x_stage_probe02.py")
X = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X)

CONTRACT_02_SRC = "docs/specs/r3_train_contract_02.json"
CONTRACT_02_DST = "r3_train_contract_02.json"
CONTRACT_01_DST = "r3_train_contract_01.json"


def _raw_sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


# --- FILES: the exact pair, both contracts, no regex ---------------------------------------------

def test_files_carries_contract_02_pair_and_keeps_contract_01():
    assert (CONTRACT_02_SRC, CONTRACT_02_DST) in payload.FILES, \
        "contract 02 is not in payload.FILES -- the payload cannot reach the kernel's contract"
    assert ("docs/specs/r3_train_contract_01.json", CONTRACT_01_DST) in payload.FILES, \
        "contract 01 was dropped -- it must ship ALONGSIDE 02 (the R3-3u control + R3-3r receipt)"


def test_no_duplicate_destination_names_in_files():
    """S1's collision guard, made durable: two entries writing the same payload dst would have one
    silently overwrite the other at build time."""
    dsts = [dst for _src, dst in payload.FILES]
    assert len(dsts) == len(set(dsts)), \
        f"duplicate payload destination(s): {sorted({d for d in dsts if dsts.count(d) > 1})}"


# --- the manifest entry: sha of the bytes on disk, and a NO-OP re-freeze --------------------------

def test_manifest_entry_sha_is_the_contract_bytes_on_disk():
    man = payload.json.loads(payload.MANIFEST.read_text(encoding="utf-8"))
    entry = next((e for e in man["files"] if e["dst"] == CONTRACT_02_DST), None)
    assert entry is not None, "the manifest ships no contract 02 -- re-freeze after adding it to FILES"
    assert entry["src"] == CONTRACT_02_SRC
    assert entry["sha256"] == _raw_sha(CONTRACT_02_SRC), \
        "the manifest's contract-02 sha is not the sha256 of the bytes on disk"


def test_re_freeze_is_a_no_op():
    """A re-freeze recomputes every sha from the repo; if the committed manifest already matches the
    bytes on disk AND lists FILES in order, that recomputation is byte-identical -- a NO-OP. Proven
    WITHOUT writing the tracked manifest: assert it is already in sync with the repo."""
    man = payload.json.loads(payload.MANIFEST.read_text(encoding="utf-8"))
    assert [(e["src"], e["dst"]) for e in man["files"]] == list(payload.FILES), \
        "manifest file list drifted from FILES (order or membership) -- a re-freeze would change it"
    for e in man["files"]:
        assert e["sha256"] == payload.sha256(ROOT / e["src"]), \
            f"{e['src']} on disk differs from its frozen sha -- a re-freeze would rewrite the manifest"


# --- the PREF presence check names both contracts ------------------------------------------------

def test_pref_presence_check_names_both_contracts():
    sh = (ROOT / "sft/kaggle/build_and_push.sh").read_text(encoding="utf-8")
    m = re.search(r"for PREF_FILE in (.+?); do", sh, re.S)
    assert m, "the PREF payload-presence loop was not found in build_and_push.sh"
    loop = m.group(1)
    assert CONTRACT_02_DST in loop, "the PREF check does not require contract 02 (the kernel's address)"
    assert CONTRACT_01_DST in loop, "the PREF check stopped requiring contract 01 (it must still ship)"


# --- reachability still REFUSES without contract 02 (the same predicate that went green) ----------

def test_reachability_refuses_when_contract_02_absent():
    raw = _raw_sha(CONTRACT_02_SRC)
    lacking = {"files": [{"src": "x", "dst": CONTRACT_01_DST, "sha256": "d" * 64}]}
    ok, reason = X.contract_reachable(lacking, CONTRACT_02_DST, raw)
    assert not ok and "ships no" in reason


def test_reachability_true_for_the_real_manifest():
    raw = _raw_sha(CONTRACT_02_SRC)
    man = payload.json.loads(payload.MANIFEST.read_text(encoding="utf-8"))
    ok, reason = X.contract_reachable(man, CONTRACT_02_DST, raw)
    assert ok and reason == "reachable", \
        "the committed manifest cannot reach contract 02 -- R3-3y's whole point is unmet"


# --- purity: no training library imported at module level ----------------------------------------

_TRAINING_LIBS = {"t" + "r" + "l", "transformers", "torch", "peft", "accelerate",
                  "bitsandbytes", "datasets"}


def _module_level_imports(src: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_no_training_library_imported_at_module_level():
    for rel in ("tests/test_r3_3y_payload_contract02.py", "sft/kaggle/payload.py"):
        got = _module_level_imports((ROOT / rel).read_text(encoding="utf-8"))
        assert not (got & _TRAINING_LIBS), \
            f"{rel} imports a training library at module level: {got & _TRAINING_LIBS}"


if __name__ == "__main__":
    test_files_carries_contract_02_pair_and_keeps_contract_01()
    test_manifest_entry_sha_is_the_contract_bytes_on_disk()
    test_re_freeze_is_a_no_op()
    test_pref_presence_check_names_both_contracts()
    test_reachability_refuses_when_contract_02_absent()
    test_reachability_true_for_the_real_manifest()
    test_no_training_library_imported_at_module_level()
    print("r3_3y payload contract 02: OK")
