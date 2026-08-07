"""R3-2v STEP 8 — the candidate freeze, and the NEGATIVE CONTROL that proves it fires.

A freeze nobody verifies is a comment. 6e412c6 edited two frozen files and a green host suite plus a
green hermetic gate said nothing for three units. So the guard is asserted the only way that means
anything: mutate ONE byte of a frozen candidate artifact and require scripts/check_state.py to go
red and NAME the candidate registry.

The mutation is made on a COPY of the repo tree, never in place — a test that edits a frozen file
and restores it afterwards would leave the repo broken if it failed midway.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_protocol as C  # noqa: E402

# What check_state.py reads: STATE.md, both freeze registries (one pins tests/test_r3_p1p4.py), and
# every repo-relative path a DONE line names. Model weights are excluded — sft/runs is 167M of
# adapter blobs the guard never opens.
NEEDED = ("docs", "scripts", "tests", "sft/eval", "sft/kaggle", "sft/data", "sft/runs")
IGNORE = ("__pycache__", "*.pyc", "archive", "logs", "dataset", ".push",
          "checkpoint-*", "*.safetensors", "*.bin", "*.pt", "*.gguf")


def test_all_nine_artifacts_are_pinned():
    # R3-3a added the GRADING contract (the 8th); R3-3c added the PAIRING RULING amendment (the 9th),
    # pinned before any pair artifact existed. The count and the name set are spelled out rather
    # than derived, so that ADDING a pre-registration is a visible edit here and DROPPING one can
    # never pass quietly.
    assert set(C.FROZEN_PATHS) == set(C.FROZEN_SHAS)
    assert len(C.FROZEN_SHAS) == 9
    named = {k.split("@")[0] for k in C.FROZEN_SHAS}
    assert named == {"docs/specs/r3_cand_contract.md", "scripts/r3_cand_ingest.py",
                     "sft/kaggle/cand_rows.py", "sft/kaggle/kernel_r3_cand.py",
                     "sft/data/r3_cand_selected_ids.json",
                     "docs/specs/r3_pair_yield_contract.json",
                     "docs/specs/r3_cand_shard_amendment.json",
                     "docs/specs/r3_grade_contract.json",
                     "docs/specs/r3_pair_yield_amendment_01.json"}


def test_freeze_holds_right_now():
    assert C.frozen_drift() == []
    assert C.main([]) == 0


def test_drift_is_detected_and_names_the_file(tmp_path, monkeypatch):
    victim = tmp_path / "cand_rows.py"
    victim.write_text(C.FROZEN_PATHS["sft/kaggle/cand_rows.py@R3-2v"]
                      .read_text(encoding="utf-8") + "\n# one byte\n", encoding="utf-8")
    monkeypatch.setitem(C.FROZEN_PATHS, "sft/kaggle/cand_rows.py@R3-2v", victim)
    assert C.frozen_drift() == ["sft/kaggle/cand_rows.py@R3-2v"]


def test_a_missing_frozen_file_counts_as_drift(tmp_path, monkeypatch):
    """An absent contract cannot be byte-identical to the one that was frozen."""
    monkeypatch.setitem(C.FROZEN_PATHS, "docs/specs/r3_cand_contract.md@R3-2v",
                        tmp_path / "gone.md")
    assert "docs/specs/r3_cand_contract.md@R3-2v" in C.frozen_drift()


def test_repin_is_not_a_write_flag():
    """Re-pinning belongs in a commit with a DECISIONS line, not in a command that turns a red
    guard green. There must be no --write."""
    body = (ROOT / "scripts/r3_cand_protocol.py").read_text(encoding="utf-8")
    assert '"--write"' not in body
    assert C.repin() == C.frozen_shas()


# --- the negative control: one mutated byte must fail check_state ------------------------------

def _mirror(dst: Path):
    """A minimal copy of the tree check_state.py reads. Symlinks are avoided (Windows)."""
    for rel in NEEDED:
        src = ROOT / rel
        if src.exists():
            shutil.copytree(src, dst / rel, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(*IGNORE))
    return dst


def test_check_state_goes_red_on_a_mutated_frozen_candidate_byte(tmp_path):
    tree = _mirror(tmp_path / "repo")
    ok = subprocess.run([sys.executable, str(tree / "scripts/check_state.py")],
                        cwd=tree, capture_output=True, text=True, timeout=300)
    assert ok.returncode == 0, f"the MIRROR itself is not clean:\n{ok.stdout}\n{ok.stderr}"

    victim = tree / "sft/kaggle/cand_rows.py"
    victim.write_text(victim.read_text(encoding="utf-8").replace(
        'CAND_PATH = "cand"', 'CAND_PATH = "Cand"', 1), encoding="utf-8")
    bad = subprocess.run([sys.executable, str(tree / "scripts/check_state.py")],
                         cwd=tree, capture_output=True, text=True, timeout=300)
    assert bad.returncode == 1, f"a mutated frozen byte was ACCEPTED:\n{bad.stdout}"
    out = bad.stdout + bad.stderr
    assert "R3 CAND FREEZE DRIFTED" in out
    assert "sft/kaggle/cand_rows.py@R3-2v" in out
    assert "do NOT re-pin" in out
