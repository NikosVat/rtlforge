#!/usr/bin/env python3
"""R3-3f STEP 2 — derive the SEGMENT-2 ids artifact the sampled kernel will read.

sft/data/r3_pool_growth_01_selected_ids.json — a NEW name, never segment 1's. D90 keeps
sft/data/r3_cand_selected_ids.json byte-identical to its R3-2v freeze (0d58020c1457..), so the
second segment gets a SIBLING file; shipping segment-2 bytes under segment 1's destination name was
rejected as hidden drift (D93).

SCHEMA IS SEGMENT 1'S, EXACTLY — {ids, n_selected, pool_sha256, selection_seed}. Not a stylistic
choice: kernel_r3_cand._resolve_work reads ids/n_selected and the [select] banner formats
sel['pool_sha256'][:12] and sel['selection_seed'], and scripts/r3_cand_ingest.check_id_set copies
both into the receipt. A file missing a key crashes a GPU session, not a test.

selection_seed is null BECAUSE D89's rule is SEEDLESS — sort the unpooled source=original task_ids
ascending, take the first 24. Copying segment 1's 20260806 would name a seed that selected a
different set of problems; null is the accurate encoding of "no seed was drawn".

THIS SCRIPT DECIDES NOTHING. Every id comes from sft/runs/r3_pool_growth/selection.json, which is
opened READ-ONLY and is byte-frozen at 94017e96980e.. from R3-3d. The assertions below re-prove the
properties that artifact already claims, against the SAME modules R3-3d resolved them from.

    python scripts/r3_pool_growth_ids.py            # idempotent: two runs, byte-identical output
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_overlap as OV  # noqa: E402  — the corpus AND the LEG_A eval ids
import r3_shard_plan as SP  # noqa: E402  — segment 1's id list

SELECTION = ROOT / "sft/runs/r3_pool_growth/selection.json"
OUT = ROOT / "sft/data/r3_pool_growth_01_selected_ids.json"
SEGMENT = "pool_growth_01"
WANT_SOURCE = "original"


class IdsError(SystemExit):
    """Hard fail — the derived list disagrees with the frozen selection or with the corpus."""


def _sha_bytes(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selection() -> dict:
    return json.loads(SELECTION.read_text(encoding="utf-8"))


def partition_order(sel: dict) -> list[str]:
    """The 24 ids in the PINNED 12/12 partition order — shard 0's problems then shard 1's, read off
    the frozen artifact rather than re-sliced here. It coincides with ascending sort because D76
    partitions contiguously over an already-sorted selection; asserted, not assumed."""
    return [pid for s in sel["partition"]["shards"] for pid in s["prompt_ids"]]


def build() -> dict:
    sel = selection()
    if sel["segment"] != SEGMENT:
        raise IdsError(f"{SELECTION.name}: segment={sel['segment']!r}, expected {SEGMENT!r}")

    ids = partition_order(sel)
    n_want = sel["selection"]["n"]

    # 1 — the list IS the frozen selection, in the pinned partition order, and sorted.
    if ids != sel["selection"]["ids"]:
        raise IdsError("the 12/12 partition order does not reproduce selection.ids — the frozen "
                       "artifact disagrees with itself; NOTHING was written.")
    if ids != sorted(ids):
        raise IdsError(f"the selection order is not ascending: {ids[:5]}")
    if len(ids) != n_want or len(set(ids)) != n_want:
        raise IdsError(f"{len(ids)} ids ({len(set(ids))} distinct), expected {n_want}")

    # 2 — source=original ONLY, read from the corpus module R3-3d resolved it from (D89).
    with open(OV.POOL, encoding="utf-8") as f:
        source = {p["task_id"]: p["source"] for p in map(json.loads, filter(str.strip, f))}
    missing = [i for i in ids if i not in source]
    if missing:
        raise IdsError(f"{len(missing)} selected id(s) absent from the corpus, first {missing[:5]}")
    wrong = sorted(i for i in ids if source[i] != WANT_SOURCE)
    if wrong:
        raise IdsError(f"{len(wrong)} selected id(s) are not source={WANT_SOURCE}, first "
                       f"{wrong[:5]} — a segment padded with templated_seq cannot raise the pair "
                       "ceiling (D89).")

    # 3 — disjoint from segment 1's 82 pool ids (D90).
    seg1 = SP.selected_ids()
    overlap = sorted(set(ids) & set(seg1))
    if overlap:
        raise IdsError(f"{len(overlap)} selected id(s) already in segment 1's {len(seg1)}, first "
                       f"{overlap[:5]} — segment 2 must be DISJOINT.")

    # 4 — disjoint from the 197 LEG_A_SPLITS eval ids; an overlap means training on eval.
    eval_ids = set(OV.eval_ids())
    contam = sorted(set(ids) & eval_ids)
    if contam:
        raise IdsError(f"{len(contam)} selected id(s) appear in the {len(eval_ids)} LEG_A eval ids, "
                       f"first {contam[:5]}")

    return {"ids": ids, "n_selected": len(ids), "pool_sha256": _sha_bytes(OV.POOL),
            "selection_seed": None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3-3f segment-2 ids artifact (deterministic, no GPU)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)

    rec = build()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic: sort_keys, indent 2, LF, trailing newline — segment 1's exact serialization.
    out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    print(f"SEGMENT-2 IDS OK — {rec['n_selected']} problems, source={WANT_SOURCE} only, segment "
          f"{SEGMENT}")
    print(f"  disjoint: 0 of {len(SP.selected_ids())} segment-1 ids, 0 of "
          f"{len(set(OV.eval_ids()))} LEG_A eval ids")
    print(f"  pool_sha256 {rec['pool_sha256'][:12]}.., selection_seed None (D89's rule is seedless)")
    shown = out.as_posix()                         # --out may point outside the repo (re-derivation)
    if out.is_relative_to(ROOT):
        shown = out.relative_to(ROOT).as_posix()
    print(f"  wrote {shown} — segment 1's ids artifact UNTOUCHED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
