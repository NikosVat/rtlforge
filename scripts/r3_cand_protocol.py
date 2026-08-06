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

# The six artifacts the candidate pre-registration consists of, keyed <path>@<freeze unit> so a
# failure names WHICH freeze moved. R3-2w added the pair-yield contract: it is the R3-3 ADMISSION
# gate on the candidate set, pre-registered BLIND (written while the four artifacts did not exist).
FROZEN_PATHS = {
    "docs/specs/r3_cand_contract.md@R3-2v": ROOT / "docs/specs/r3_cand_contract.md",
    "scripts/r3_cand_ingest.py@R3-2v": ROOT / "scripts/r3_cand_ingest.py",
    "sft/kaggle/cand_rows.py@R3-2v": ROOT / "sft/kaggle/cand_rows.py",
    "sft/kaggle/kernel_r3_cand.py@R3-2v": ROOT / "sft/kaggle/kernel_r3_cand.py",
    "sft/data/r3_cand_selected_ids.json@R3-2v": ROOT / "sft/data/r3_cand_selected_ids.json",
    "docs/specs/r3_pair_yield_contract.json@R3-2w": ROOT / "docs/specs/r3_pair_yield_contract.json",
}

FROZEN_SHAS = {
    "docs/specs/r3_cand_contract.md@R3-2v":
        "3bc0cdad816eeb16f95e2ff89582b7eff0c9baff266e653e0c5172e657544b56",
    "scripts/r3_cand_ingest.py@R3-2v":
        "986660965f7e8b734eb49881df89c986b535e19ac91f29ddbf95d52ff849f6ea",
    "sft/kaggle/cand_rows.py@R3-2v":
        "60fe405e45ed3bfc31b4f3ad484402db9bb62f1e082cba718f0ddd6a19f7192f",
    "sft/kaggle/kernel_r3_cand.py@R3-2v":
        "0ed8ae0f304cf50e2f6eebd34f5f9609d7720d49d4d852b661b52d75b20156b1",
    "sft/data/r3_cand_selected_ids.json@R3-2v":
        "0d58020c145734e0035a3e2fefb9aa2f99f94d5b9f54520199dc46875dc2e9a7",
    "docs/specs/r3_pair_yield_contract.json@R3-2w":
        "2ffae50521574301526fa79c987b26ac662d0560627080010d86c2cba8cb217e",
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
