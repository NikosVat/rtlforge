"""R3-2c STEP 3 — concatenate sharded candidate parts into one r3_candidates.jsonl.

A budget-abort run (kernel_r3 throughput probe) tells the operator to split the 350-prompt pool
into N Kaggle sessions, each writing r3_candidates.part<i>of<N>.jsonl over a DISJOINT set of
prompt_ids (partitioned lexicographically; see sft/kaggle/kernel_r3.py). This tool stitches the
parts back together.

GUARANTEES:
  * byte-IDENTICAL to the unsharded run: rows are written in canonical order (sorted by
    (prompt_id, candidate_idx)) with sort_keys JSON, so `merge --parts A B` equals `merge --parts
    AB_combined` cmp-for-cmp. Sharding never changes a candidate's content because the per-candidate
    seed is position-independent (kernel_r3._candidate_seed).
  * HARD-FAIL on any duplicate (prompt_id, candidate_idx) across parts — shards must be DISJOINT.
    A duplicate whose two rows DISAGREE on content (a "conflicting duplicate") gets its own message.
  * merge does NOT check coverage: a truncated/short part yields a file MISSING prompt_ids, which is
    caught downstream by `validate_candidates --strict` (coverage), never silently accepted here.

merge is the concatenator only; the caller MUST then run the strict ingest gate:
    python -m sft.pref.validate_candidates --candidates <out> --pool <pool> --strict --out <rep>

CLI: python -m sft.pref.merge_candidates --parts PATH [PATH ...] --out PATH
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


class MergeError(Exception):
    """Hard-fail; str(e) is the precise one-line operator message."""


def _iter_rows(path):
    """Yield (lineno, row) from a jsonl part. Raises MergeError on non-UTF-8 / bad JSON."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise MergeError(f"{path}: non-UTF-8 at offset {e.start}") from None
    for lineno, ln in enumerate(text.splitlines(), 1):
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except json.JSONDecodeError as e:
            raise MergeError(f"{path} line {lineno}: not valid JSON ({e.msg})") from None
        if not isinstance(r, dict) or "prompt_id" not in r or "candidate_idx" not in r:
            raise MergeError(
                f"{path} line {lineno}: row missing prompt_id/candidate_idx (not a candidate)")
        yield lineno, r


def _merge_meta(part_paths, out_path) -> bool:
    """Carry the run-config record forward onto the merged artifact (validate --strict REQUIRES it).
    Every part of one run maps to the same sidecar name (kernel_r3._meta_path keys off the stem
    before the first '.', so r3_candidates.part<i>of<N>.jsonl -> r3_candidates.meta.json). All
    present parts must agree except on `shard`; the merged record is written with shard=None."""
    from sft.kaggle.kernel_r3 import _meta_path
    metas = []
    for p in part_paths:
        mp = Path(_meta_path(p))
        if mp.exists():
            metas.append((mp, json.loads(mp.read_text(encoding="utf-8"))))
    if not metas:
        return False                      # fixture path: no run-config records to carry
    ref_path, ref = metas[0]
    for mp, m in metas[1:]:
        if {k: v for k, v in m.items() if k != "shard"} != \
           {k: v for k, v in ref.items() if k != "shard"}:
            raise MergeError(
                f"run-config mismatch: {mp} disagrees with {ref_path} — parts were generated "
                "under DIFFERENT decode/load configs; do not merge them")
    Path(_meta_path(out_path)).write_text(
        json.dumps(dict(ref, shard=None), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return True


def merge(part_paths, out_path=None) -> dict:
    """Concatenate parts, hard-fail on any duplicate key, write canonical output. Returns info."""
    if not part_paths:
        raise MergeError("no --parts given")
    seen: dict[tuple, str] = {}
    rows: list[dict] = []
    for path in part_paths:
        for _lineno, r in _iter_rows(path):
            key = (r["prompt_id"], r["candidate_idx"])
            canon = json.dumps(r, sort_keys=True)
            if key in seen:
                what = "duplicate" if seen[key] == canon else "CONFLICTING duplicate"
                raise MergeError(
                    f"{what} (prompt_id={key[0]!r}, candidate_idx={key[1]}) across parts — "
                    "shards must cover DISJOINT prompt_ids; do not merge overlapping parts")
            seen[key] = canon
            rows.append(r)
    rows.sort(key=lambda r: (r["prompt_id"], r["candidate_idx"]))
    info = {"parts": [str(p) for p in part_paths], "n_rows": len(rows),
            "n_prompts": len({r["prompt_id"] for r in rows})}
    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        info["meta_written"] = _merge_meta(part_paths, out_path)
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Merge sharded R3 candidate parts into one jsonl")
    ap.add_argument("--parts", nargs="+", required=True, help="r3_candidates.part<i>of<N>.jsonl ...")
    ap.add_argument("--out", required=True, help="merged output (e.g. sft/data/r3_candidates.jsonl)")
    args = ap.parse_args(argv)
    try:
        info = merge(args.parts, args.out)
    except MergeError as e:
        print(f"MERGE FAILED: {e}", file=sys.stderr)
        return 1
    print(f"merged {len(info['parts'])} parts -> {args.out}: {info['n_rows']} rows, "
          f"{info['n_prompts']} prompts")
    print("NEXT (required): validate coverage before build_pairs —\n"
          f"  python -m sft.pref.validate_candidates --candidates {args.out} "
          "--pool sft/data/r3_prompt_pool.jsonl --strict --out sft/data/r3_candidates.validate.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
