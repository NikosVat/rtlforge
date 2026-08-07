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


# The ELEVEN entries as they stand at R3-3h, sha for sha — the literal MIRROR of
# r3_cand_protocol.FROZEN_SHAS. Every entry appears here, so the registry and this file can never
# diverge unnoticed: R3-3e found the registry holding ten pins while this file still carried the
# nine pre-R3-3d literals, and nothing was red. test_every_registry_entry_matches_the_literal_here
# below is what makes that impossible now.
PINNED_AT_R3_3H = {
    "docs/specs/r3_cand_contract.md@R3-2v":
        "3bc0cdad816eeb16f95e2ff89582b7eff0c9baff266e653e0c5172e657544b56",
    # RE-PINNED at R3-3h (D95): segment-aware `--segment`, proved inert on its OUTPUT bytes.
    # Was 986660965f7e8b734eb49881df89c986b535e19ac91f29ddbf95d52ff849f6ea at R3-2v.
    "scripts/r3_cand_ingest.py@R3-3h":
        "5d4d2f0caa33ab8f731bd9530fa2bc968ddcc2586b67f11a3bb2eca59bcce624",
    "sft/kaggle/cand_rows.py@R3-2v":
        "60fe405e45ed3bfc31b4f3ad484402db9bb62f1e082cba718f0ddd6a19f7192f",
    # RE-PINNED at R3-3f (D94): the baked SEGMENT_FLAG_LINE, one line, default literal unchanged.
    # Was f8bdd655a8fb575fc9486ca805030d686aaaa3511c24e8d713732557139338c8 at R3-2w-a.
    "sft/kaggle/kernel_r3_cand.py@R3-3f":
        "45b63c521f390f7b8c734f8b6263ffe367a7092631afdbbab27a64259ee5863d",
    "sft/data/r3_cand_selected_ids.json@R3-2v":
        "0d58020c145734e0035a3e2fefb9aa2f99f94d5b9f54520199dc46875dc2e9a7",
    "docs/specs/r3_pair_yield_contract.json@R3-2w":
        "2ffae50521574301526fa79c987b26ac662d0560627080010d86c2cba8cb217e",
    "docs/specs/r3_cand_shard_amendment.json@R3-2w-a":
        "cd431ab0c53a910c38076f953b979153ef788acdbbdf4dc08b297be47a7c81c2",
    "docs/specs/r3_grade_contract.json@R3-3a":
        "d6a9bdb9b6d27a234e8cf7fe9206e9a32d40c57eaaaec0b14502502d08b43ea1",
    "docs/specs/r3_pair_yield_amendment_01.json@R3-3c":
        "9b3240f6cc01375688bf69de4aa6df908193385e9cc491480ca54be097ae6d45",
    "docs/specs/r3_pool_growth_amendment_01.json@R3-3d":
        "b2eba3a696bebc6ccfb1c69d2152398fb4933d14fe3d264a5bf8ebf07e1f85dd",
    "sft/data/r3_pool_growth_01_selected_ids.json@R3-3f":
        "f79bfff76d904bbf787d2886b39dd4cd3fcff97dc38638ace42fab9d1a707c60",
}

# The NINE entries as they stood at R3-3c, sha for sha. Kept as the negative control on every
# later "this is a SIBLING addition" claim: R3-3d's tenth entry moved none of them, and R3-3f moved
# exactly ONE — the kernel — which is the whole content of D94 and is asserted below by name.
NINE_AT_R3_3C = {
    "docs/specs/r3_cand_contract.md@R3-2v":
        "3bc0cdad816eeb16f95e2ff89582b7eff0c9baff266e653e0c5172e657544b56",
    "scripts/r3_cand_ingest.py@R3-2v":
        "986660965f7e8b734eb49881df89c986b535e19ac91f29ddbf95d52ff849f6ea",
    "sft/kaggle/cand_rows.py@R3-2v":
        "60fe405e45ed3bfc31b4f3ad484402db9bb62f1e082cba718f0ddd6a19f7192f",
    "sft/kaggle/kernel_r3_cand.py@R3-2w-a":
        "f8bdd655a8fb575fc9486ca805030d686aaaa3511c24e8d713732557139338c8",
    "sft/data/r3_cand_selected_ids.json@R3-2v":
        "0d58020c145734e0035a3e2fefb9aa2f99f94d5b9f54520199dc46875dc2e9a7",
    "docs/specs/r3_pair_yield_contract.json@R3-2w":
        "2ffae50521574301526fa79c987b26ac662d0560627080010d86c2cba8cb217e",
    "docs/specs/r3_cand_shard_amendment.json@R3-2w-a":
        "cd431ab0c53a910c38076f953b979153ef788acdbbdf4dc08b297be47a7c81c2",
    "docs/specs/r3_grade_contract.json@R3-3a":
        "d6a9bdb9b6d27a234e8cf7fe9206e9a32d40c57eaaaec0b14502502d08b43ea1",
    "docs/specs/r3_pair_yield_amendment_01.json@R3-3c":
        "9b3240f6cc01375688bf69de4aa6df908193385e9cc491480ca54be097ae6d45",
}


def test_all_eleven_artifacts_are_pinned():
    # R3-3a added the GRADING contract (the 8th); R3-3c added the PAIRING RULING amendment (the
    # 9th), pinned before any pair artifact existed; R3-3d added the POOL-GROWTH ruling (the 10th),
    # pinned before a single segment-2 problem was chosen; R3-3f added the SEGMENT-2 ids artifact
    # (the 11th), pinned before any staging or generation could consume it. The count and the name
    # set are spelled out rather than derived, so that ADDING a pre-registration is a visible edit
    # here and DROPPING one can never pass quietly.
    assert set(C.FROZEN_PATHS) == set(C.FROZEN_SHAS)
    assert len(C.FROZEN_SHAS) == 11
    named = {k.split("@")[0] for k in C.FROZEN_SHAS}
    assert named == {"docs/specs/r3_cand_contract.md", "scripts/r3_cand_ingest.py",
                     "sft/kaggle/cand_rows.py", "sft/kaggle/kernel_r3_cand.py",
                     "sft/data/r3_cand_selected_ids.json",
                     "docs/specs/r3_pair_yield_contract.json",
                     "docs/specs/r3_cand_shard_amendment.json",
                     "docs/specs/r3_grade_contract.json",
                     "docs/specs/r3_pair_yield_amendment_01.json",
                     "docs/specs/r3_pool_growth_amendment_01.json",
                     "sft/data/r3_pool_growth_01_selected_ids.json"}


def test_every_registry_entry_matches_the_literal_here():
    """THE DIVERGENCE GUARD (R3-3f). The registry and this file must agree entry for entry, both
    ways — a pin added, dropped, re-keyed or re-valued in scripts/r3_cand_protocol.py without the
    matching literal edit here fails RIGHT HERE.

    It exists because that divergence actually happened and nothing caught it: R3-3d pinned a tenth
    artifact, this file kept asserting only the nine pre-R3-3d literals, and R3-3e had to notice by
    reading. `==` on the whole dict, not a loop over one side, so a MISSING literal is as red as a
    wrong one."""
    assert C.FROZEN_SHAS == PINNED_AT_R3_3H


RE_PINNED = {
    # file prefix -> (the key it must now carry, the sha D94/D95 record). EXACTLY TWO artifacts have
    # ever moved, each in the same commit as its DECISIONS line and each under a proof: the kernel
    # (D94, one line, identical ast value for SELECTED_NAME) and the ingest (D95, segment-aware,
    # identical receipt bytes for segment 1).
    "sft/kaggle/kernel_r3_cand.py": (
        "sft/kaggle/kernel_r3_cand.py@R3-3f",
        "45b63c521f390f7b8c734f8b6263ffe367a7092631afdbbab27a64259ee5863d"),
    "scripts/r3_cand_ingest.py": (
        "scripts/r3_cand_ingest.py@R3-3h",
        "5d4d2f0caa33ab8f731bd9530fa2bc968ddcc2586b67f11a3bb2eca59bcce624"),
}


def test_only_the_two_recorded_re_pins_moved_and_both_moved_deliberately():
    """The freeze claim, split in two.

    SIBLINGS: the seven other R3-3c pins are still present under their ORIGINAL freeze-unit tag and
    their ORIGINAL sha — including the pair-yield contract's 2ffae5052157.. and segment 1's
    selection 0d58020c1457.., which D90 requires to be byte-identical to its R3-2v freeze.

    THE RE-PINS: the kernel is re-keyed @R3-2w-a -> @R3-3f under D94 and the ingest @R3-2v ->
    @R3-3h under D95, so each old key must be GONE and each new sha must be the one its DECISIONS
    line records. Asserting the old key's absence is what stops a re-pin from being smuggled in as
    an extra sibling."""
    for key, sha in NINE_AT_R3_3C.items():
        if key.split("@")[0] in RE_PINNED:
            assert key not in C.FROZEN_SHAS, f"{key} is a superseded key and must be GONE"
            continue
        assert key in C.FROZEN_SHAS, f"{key} vanished from the registry"
        assert C.FROZEN_SHAS[key] == sha, (f"{key} was RE-PINNED: {sha[:12]}.. -> "
                                           f"{C.FROZEN_SHAS[key][:12]}..")
    for key, sha in RE_PINNED.values():
        assert C.FROZEN_SHAS[key] == sha
    assert set(C.FROZEN_SHAS) - set(NINE_AT_R3_3C) == {
        "docs/specs/r3_pool_growth_amendment_01.json@R3-3d",
        "sft/data/r3_pool_growth_01_selected_ids.json@R3-3f",
        "sft/kaggle/kernel_r3_cand.py@R3-3f",
        "scripts/r3_cand_ingest.py@R3-3h"}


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
