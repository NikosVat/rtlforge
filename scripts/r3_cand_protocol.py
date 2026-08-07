#!/usr/bin/env python3
"""R3-2v STEP 8 — the CANDIDATE pre-registration freeze, pinned BY BYTES (D67).

A separate registry from sft/eval/r3_p1_protocol.FROZEN_SHAS on purpose. That one pins the P1-P4
pre-registration (the evaluator, its tests, the arm contract) and is itself frozen; this one pins the
CANDIDATE pre-registration. Two claims, two registries, two failure messages that each name what
actually moved. scripts/check_state.py verifies BOTH, every unit.

WHY BY BYTES. 6e412c6 edited two frozen files — comment-only, but a freeze is a byte claim — while
its commit message advertised an unrelated change, and a green host suite plus a green hermetic gate
never noticed. It surfaced only when R3-2u ran a manual sha compare by hand. Nothing is watching
unless something is pinned.

Text-sha256 (universal-newline decoded), the same primitive r3_p1_protocol uses, so a CRLF checkout
cannot false-fire the guard.

FREEZE MEANS DRIFT IS VISIBLE, NOT FORBIDDEN. Changing a frozen file is allowed; doing it silently
is not. Re-pin the sha in the SAME commit and append a DECISIONS line saying why. What is forbidden
is re-pinning to make a red guard go green after the fact.

    python scripts/r3_cand_protocol.py --check
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The artifacts the candidate pre-registration consists of, keyed <path>@<freeze unit> so a failure
# names WHICH freeze moved. R3-2w added the pair-yield contract: it is the R3-3 ADMISSION gate on the
# candidate set, pre-registered BLIND (written while the four artifacts did not exist). R3-2w-a added
# the SHARD AMENDMENT — a NEW sibling line, the D39 amendment pattern, never an in-place edit of the
# contract it amends (D66, D67).
#
# kernel_r3_cand.py IS RE-PINNED at R3-2w-a (D77). It gained the baked SHARD_FLAG_LINE, because
# generation must now run as two sessions and an env-only flag never reaches Kaggle. That is a
# DELIBERATE, SAME-COMMIT re-pin with a DECISIONS line — the mechanism this module documents — not a
# re-pin to make a red guard go green. Its contract, ingest, row module and selection are untouched.
FROZEN_PATHS = {
    "docs/specs/r3_cand_contract.md@R3-2v": ROOT / "docs/specs/r3_cand_contract.md",
    "scripts/r3_cand_ingest.py@R3-3h": ROOT / "scripts/r3_cand_ingest.py",
    "sft/kaggle/cand_rows.py@R3-2v": ROOT / "sft/kaggle/cand_rows.py",
    "sft/kaggle/kernel_r3_cand.py@R3-3f": ROOT / "sft/kaggle/kernel_r3_cand.py",
    "sft/data/r3_cand_selected_ids.json@R3-2v": ROOT / "sft/data/r3_cand_selected_ids.json",
    "docs/specs/r3_pair_yield_contract.json@R3-2w": ROOT / "docs/specs/r3_pair_yield_contract.json",
    "docs/specs/r3_cand_shard_amendment.json@R3-2w-a":
        ROOT / "docs/specs/r3_cand_shard_amendment.json",
    # R3-3a: the GRADING contract — frozen before the 656 candidates were graded (D66). It belongs
    # in THIS registry (the candidate pre-registration) rather than a third one: it pre-registers a
    # mechanism applied to the candidate set, and a third registry would only be a third place to
    # forget to look. Nothing above is re-pinned.
    "docs/specs/r3_grade_contract.json@R3-3a": ROOT / "docs/specs/r3_grade_contract.json",
    # R3-3c: the PAIRING RULING, pinned BEFORE any pair artifact exists. A sibling amendment, never
    # an in-place edit of the contract it amends (D66/D67) — r3_pair_yield_contract.json above stays
    # byte-identical to its R3-2w freeze. Nothing else is re-pinned.
    "docs/specs/r3_pair_yield_amendment_01.json@R3-3c":
        ROOT / "docs/specs/r3_pair_yield_amendment_01.json",
    # R3-3d: the POOL-GROWTH ruling, pinned BEFORE a single segment-2 problem was chosen. Another
    # sibling — it governs the composition of the NEXT candidate segment and touches neither the
    # pairing rule nor the yield gate it exists to clear. NOTHING above is re-pinned.
    "docs/specs/r3_pool_growth_amendment_01.json@R3-3d":
        ROOT / "docs/specs/r3_pool_growth_amendment_01.json",
    # R3-3f: the SEGMENT-2 ids artifact, derived from the frozen selection and pinned BEFORE any
    # staging or generation could consume it. A SIBLING of the R3-2v selection above, never a
    # replacement — sft/data/r3_cand_selected_ids.json stays byte-identical to its own freeze (D90).
    "sft/data/r3_pool_growth_01_selected_ids.json@R3-3f":
        ROOT / "sft/data/r3_pool_growth_01_selected_ids.json",
}

FROZEN_SHAS = {
    "docs/specs/r3_cand_contract.md@R3-2v":
        "3bc0cdad816eeb16f95e2ff89582b7eff0c9baff266e653e0c5172e657544b56",
    # RE-PINNED at R3-3h (D95): `--segment` now names the artifact paths AND the pinned id list,
    # so segment 2 is reachable at all. Was 986660965f7e.. at R3-2v. The INERTNESS condition is the
    # OUTPUT, and it is proved rather than asserted: segment 1's receipt
    # sft/runs/r3_cand/ingest_receipt.json re-derives to the identical 0c30c780543a.. across this
    # edit, pinned as a literal in tests/test_r3_cand_ingest_segment.py::test_frozen_bytes*.
    "scripts/r3_cand_ingest.py@R3-3h":
        "5d4d2f0caa33ab8f731bd9530fa2bc968ddcc2586b67f11a3bb2eca59bcce624",
    "sft/kaggle/cand_rows.py@R3-2v":
        "60fe405e45ed3bfc31b4f3ad484402db9bb62f1e082cba718f0ddd6a19f7192f",
    # RE-PINNED TWICE, both times deliberately and in the same commit as their DECISIONS line:
    #   R3-2v   0ed8ae0f304cf50e2f6eebd34f5f9609d7720d49d4d852b661b52d75b20156b1
    #   R3-2w-a f8bdd655a8fb575fc9486ca805030d686aaaa3511c24e8d713732557139338c8  baked SHARD_FLAG_LINE (D77)
    #   R3-3f   the line below                                                    baked SEGMENT_FLAG_LINE (D94)
    # R3-3f is INERT by proof, not by claim: the diff is exactly one line (150), `ast` gives the
    # IDENTICAL SELECTED_NAME string on both sides, and _resolve_work is unchanged — so an unstaged
    # kernel still behaves exactly as f8bdd655a8fb.. did and segment 1 stays reproducible from it.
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


def _sha_file(path) -> str:
    """sha256 of the TEXT, universal-newline decoded — identical rule to r3_p1_protocol._sha_file."""
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def frozen_shas() -> dict[str, str]:
    return {name: _sha_file(p) for name, p in FROZEN_PATHS.items() if p.exists()}


def frozen_drift() -> list[str]:
    """The names whose bytes no longer match their freeze — empty when the freeze holds.

    A path that has gone MISSING counts as drift, not as a pass: an absent contract cannot be
    byte-identical to the one that was frozen."""
    out = []
    for name, p in FROZEN_PATHS.items():
        if not p.exists() or _sha_file(p) != FROZEN_SHAS.get(name):
            out.append(name)
    return sorted(out)


def repin() -> dict[str, str]:
    """The current shas, formatted for pasting into FROZEN_SHAS. Deliberately NOT a --write flag:
    re-pinning is a decision that belongs in a commit with a DECISIONS line, not a command that
    turns a red guard green."""
    return {name: _sha_file(p) for name, p in FROZEN_PATHS.items()}


def _check() -> int:
    moved = frozen_drift()
    if moved:
        now = frozen_shas()
        print("R3 CAND FREEZE BROKEN — " + "; ".join(
            f"{n} pinned {FROZEN_SHAS[n][:12]}.. now "
            f"{(now[n][:12] + '..') if n in now else 'MISSING'}" for n in moved)
            + ". Restore the frozen bytes, or re-pin in the SAME commit with a DECISIONS line; "
              "do NOT re-pin to make this pass.", file=sys.stderr)
        return 1
    print(f"CAND FREEZE OK — {len(FROZEN_SHAS)} artifacts byte-identical to their pinned freeze")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3-2v candidate pre-registration freeze")
    ap.add_argument("--check", action="store_true", help="verify the freeze (default)")
    ap.add_argument("--print-shas", action="store_true",
                    help="print current shas for a deliberate re-pin (does not write)")
    args = ap.parse_args(argv)
    if args.print_shas:
        for name, sha in sorted(repin().items()):
            print(f'    "{name}":\n        "{sha}",')
        return 0
    return _check()


if __name__ == "__main__":
    sys.exit(main())
