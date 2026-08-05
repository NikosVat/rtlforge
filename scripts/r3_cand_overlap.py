#!/usr/bin/env python3
"""R3-2v STEP 2 — CONTAMINATION AUDIT for the R3-2 candidate pool. BLOCKING, read-only.

The candidate pool is what R3-3 will PREFERENCE-TRAIN on. The 197 referent rows are what P1-P4
scores. If those two id sets intersect, preference training trains on eval rows and every R3 number
downstream is contaminated — so this runs BEFORE the pool is capped, selected, generated or graded,
and `intersection_n != 0` stops the unit.

The eval ids are READ from the 197 referent preds rows (leg A_4bit_nf4 of
sft/data/r3_baseline_preds.jsonl), never from a hardcoded list: a hardcoded list is a second
declaration of the eval split that can drift away from the artifact P1-P4 actually reads.

sft/pref/pool.py already runs an 8-gram + exact-duplicate CONTENT guard against public/held when
the pool is built. This is the complementary ID-level check, which that guard does not make, and it
is the one that matters for training-on-eval.

    python scripts/r3_cand_overlap.py --write     # -> sft/data/r3_cand_overlap.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

POOL = ROOT / "sft/data/r3_prompt_pool.jsonl"
# The referent artifact P1-P4 reads. Leg A of it IS the 197 eval rows (held 12 + public 155 +
# probe 30); the file also carries leg B, which is ADVISORY-ONLY and never an eval referent.
REFERENT_PREDS = ROOT / "sft/data/r3_baseline_preds.jsonl"
LEG_A = "A_4bit_nf4"
EVAL_N = 197
OUT = ROOT / "sft/data/r3_cand_overlap.json"


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha256_ids(ids) -> str:
    """sha256 of the SORTED id list itself, so the pin survives a re-serialization of the file it
    was read from but not a change to which ids it holds."""
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def _rel(path) -> str:
    """Repo-relative for display, absolute when the path is outside the repo (tmp_path fixtures)."""
    try:
        return Path(path).relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def pool_ids() -> list[str]:
    return [p["task_id"] for p in _read_jsonl(POOL)]


def eval_ids() -> list[str]:
    """The 197 referent ids, read from the preds rows. Refuses a count != 197: a short read would
    make the intersection look clean for the wrong reason."""
    ids = [r["id"] for r in _read_jsonl(REFERENT_PREDS) if r.get("leg") == LEG_A]
    if len(ids) != EVAL_N:
        raise SystemExit(
            f"R3 CAND OVERLAP — {REFERENT_PREDS.name} holds {len(ids)} leg-{LEG_A} rows, expected "
            f"{EVAL_N}. Refusing to audit against a partial referent: a short eval-id set makes an "
            "intersection look clean for the wrong reason.")
    return ids


def audit() -> dict:
    pool, ev = pool_ids(), eval_ids()
    inter = sorted(set(pool) & set(ev))
    return {
        "pool_ids_n": len(set(pool)),
        "eval_ids_n": len(set(ev)),
        "intersection_n": len(inter),
        "intersection_examples": inter[:5],
        "pool_path": POOL.relative_to(ROOT).as_posix(),
        "pool_sha256": _sha256_file(POOL),
        "eval_ids_source": f"{REFERENT_PREDS.relative_to(ROOT).as_posix()} rows where leg=={LEG_A}",
        "eval_ids_sha256": _sha256_ids(ev),
        "note": "ID-level audit. sft/pref/pool.overlap_guard already covers 8-gram + exact-duplicate "
                "CONTENT overlap; this is the training-on-eval check that one does not make.",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3-2 candidate pool vs eval id contamination audit")
    ap.add_argument("--write", action="store_true", help=f"write {OUT.name}")
    args = ap.parse_args(argv)

    rep = audit()
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8", newline="\n")
    print(f"pool={rep['pool_ids_n']} eval={rep['eval_ids_n']} "
          f"intersection={rep['intersection_n']}"
          + (f" examples={rep['intersection_examples']}" if rep["intersection_n"] else ""))
    if args.write:
        print(f"  wrote {_rel(OUT)}")
    if rep["intersection_n"]:
        print("CONTAMINATION: candidate-pool ids appear in the 197 eval rows. Preference training "
              "would train on eval rows — STOP.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
