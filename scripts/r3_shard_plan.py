#!/usr/bin/env python3
"""R3-2w-a STEP 3 — the SHARD PLAN and its PARTITION PROOF. Offline, read-only, deterministic.

The T4 candidate session ABORTED PRE-FLIGHT on its own budget check (observed 34.1 s/cand, adjusted
51.2 s/cand, projected 9.3h > the 9.0h ceiling). No candidate row was generated. Generation is
therefore split across two sessions. The SAMPLING PLAN IS UNCHANGED: POOL_CAP stays 82, the pinned
selection stays byte-identical, k stays 8, the seed band stays [20260729, 20260737). Sharding
preserves the pre-registered pool exactly; any coverage claim still says 82 of 350.

Pre-registration: docs/specs/r3_cand_shard_amendment.json (written before any shard artifact existed,
pinned in scripts/r3_cand_protocol.FROZEN_SHAS).

THE BOUNDARY FALLS ON PROBLEM BOUNDARIES, NEVER INSIDE A PROBLEM'S k=8 (D76). Preference pairs are
built WITHIN a problem (n_pass x n_fail, sft/pref/build_pairs.py), so if one problem's 8 samples
straddled two Kaggle sessions every pair from that problem would be a cross-environment comparison.
The shards are therefore CONTIGUOUS RANGES OF THE PINNED SELECTION ORDER — no re-shuffle, no re-seed,
no rebalancing by difficulty or predicted runtime.

NOT kernel_r3._shard_pool. That one partitions `k % N` over LEXICOGRAPHICALLY SORTED prompt_ids: it
is strided (so the two shards interleave rather than split) and it re-sorts, destroying the pinned
selection order this plan is defined over. It also predates the candidate contract and targets the
350-problem pool. It is left untouched; the candidate path uses THIS partition.

    python scripts/r3_shard_plan.py --strict     # exit 0 iff the partition is proven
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

import r3_cand_overlap as OV  # noqa: E402  — the eval-id reader, not a second declaration

AMENDMENT = ROOT / "docs/specs/r3_cand_shard_amendment.json"
SELECTED = ROOT / "sft/data/r3_cand_selected_ids.json"
PLAN_OUT = ROOT / "sft/runs/r3_cand/shard_plan.json"
K = 8   # not imported: this module must stay readable without the Kaggle payload on sys.path


class ShardPlanError(SystemExit):
    """Hard fail. str(e) names the violated assertion first."""


def _fail(what: str, msg: str):
    raise ShardPlanError(f"R3 SHARD PLAN FAILED [{what}] — {msg}")


def _sha256_ids(ids) -> str:
    """sha256 of the ids IN ORDER — the same primitive shape as r3_cand_overlap._sha256_ids, but
    ORDER-SENSITIVE on purpose: a reordered shard is a different shard here, because the plan's
    whole claim is that the pinned order is preserved."""
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def selected_ids(path: Path = SELECTED) -> list[str]:
    """The pinned selection, IN ITS PINNED ORDER. Never sorted, never re-shuffled.

    `path` defaults to segment 1's artifact and exists so a SECOND segment's ids artifact — same
    four-key schema by construction (scripts/r3_pool_growth_ids.py) — is read by THIS reader with
    THIS self-count check, rather than by a second copy of it."""
    sel = json.loads(path.read_text(encoding="utf-8"))
    if len(sel["ids"]) != sel["n_selected"]:
        _fail("selection", f"{path.name}: n_selected={sel['n_selected']} but "
                           f"{len(sel['ids'])} ids listed — the selection miscounts itself")
    return list(sel["ids"])


def shard_bounds(n_total: int, shard_id: int, n_shards: int) -> tuple[int, int]:
    """CONTIGUOUS half-open [lo, hi) over the PINNED order. Even division, remainder to the early
    shards. For 82/2 this is exactly [0,41) and [41,82) — the ranges the amendment pre-registers."""
    lo = shard_id * n_total // n_shards
    hi = (shard_id + 1) * n_total // n_shards
    return lo, hi


def build_plan(ids: list[str], n_shards: int) -> list[dict]:
    out = []
    for i in range(n_shards):
        lo, hi = shard_bounds(len(ids), i, n_shards)
        part = ids[lo:hi]
        out.append({"id": i, "pool_index_range": [lo, hi], "n_problems": len(part),
                    "n_completions": len(part) * K, "prompt_ids": part,
                    "prompt_ids_sha256": _sha256_ids(part)})
    return out


def prove(plan: list[dict], ids: list[str], eval_ids) -> dict:
    """Every assertion is a HARD FAILURE. This is the partition proof, not a report."""
    parts = [p["prompt_ids"] for p in plan]
    union_ordered = [pid for part in parts for pid in part]

    # 1. no shard reorders the pinned selection, and concatenating them rebuilds it EXACTLY.
    if union_ordered != ids:
        first = next((i for i, (a, b) in enumerate(zip(union_ordered, ids)) if a != b), None)
        _fail("order", f"concatenating the shards does not reproduce the pinned selection order "
                       f"(first divergence at index {first}); a shard was reordered or re-shuffled")

    # 2. union == the pinned set exactly.
    union, want = set(union_ordered), set(ids)
    if union != want:
        _fail("union", f"union != the {len(want)} pinned pool problems: "
                       f"{len(union - want)} extra, {len(want - union)} missing")

    # 3. pairwise disjoint.
    for a in range(len(parts)):
        for b in range(a + 1, len(parts)):
            inter = sorted(set(parts[a]) & set(parts[b]))
            if inter:
                _fail("disjoint", f"shards {a} and {b} share {len(inter)} problem(s), first "
                                  f"{inter[:5]} — a problem generated twice is not a partition")

    # 4. sizes sum to the pool, and no shard is empty or duplicated internally.
    total = sum(p["n_problems"] for p in plan)
    if total != len(ids):
        _fail("count", f"shard sizes sum to {total}, expected {len(ids)}")
    for p in plan:
        if not p["n_problems"]:
            _fail("count", f"shard {p['id']} is empty")
        if len(set(p["prompt_ids"])) != p["n_problems"]:
            _fail("count", f"shard {p['id']} lists a problem twice")

    # 5. contamination re-assert: zero intersection with the 197 LEG_A eval ids.
    contam = sorted(union & set(eval_ids))
    if contam:
        _fail("contamination", f"{len(contam)} sharded problem(s) appear in the "
                               f"{len(set(eval_ids))} eval ids, first {contam[:5]} — preference "
                               "training would train on eval rows")

    return {"union_equals_pool": True, "pairwise_disjoint": True,
            "order_preserved_vs_pinned": True, "n_problems": len(ids),
            "n_completions": len(ids) * K, "eval_ids_n": len(set(eval_ids)),
            "eval_intersection_n": 0}


def plan_record(n_shards: int = 2) -> dict:
    ids = selected_ids()
    amendment = json.loads(AMENDMENT.read_text(encoding="utf-8"))
    plan = build_plan(ids, n_shards)
    proof = prove(plan, ids, OV.eval_ids())

    # The plan must MATCH what was pre-registered — a plan that quietly disagrees with its own
    # amendment is a post-hoc plan wearing a pre-registration's name.
    pre = amendment["shards"]
    got = [{k: p[k] for k in ("id", "pool_index_range", "n_problems", "n_completions")}
           for p in plan]
    if got != pre:
        _fail("preregistration", f"the computed plan {got} != the pre-registered shards {pre} in "
                                 f"{AMENDMENT.name}")

    return {
        "unit": "R3-2w-a",
        "amendment": {"file": "docs/specs/r3_cand_shard_amendment.json",
                      "sha256": hashlib.sha256(
                          AMENDMENT.read_text(encoding="utf-8").encode("utf-8")).hexdigest()},
        "boundary_rule": amendment["boundary_rule"],
        "k": K,
        "n_shards": n_shards,
        "pool_cap": len(ids),
        "selection": {"file": "sft/data/r3_cand_selected_ids.json",
                      "ids_sha256_in_pinned_order": _sha256_ids(ids)},
        "shards": plan,
        "proof": proof,
        "not_evaluated_by_p1p4": True,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3 candidate shard plan + partition proof")
    ap.add_argument("--strict", action="store_true", default=True,
                    help="the default and only mode; accepted so the DoD command reads explicitly")
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--out", default=str(PLAN_OUT))
    args = ap.parse_args(argv)

    rec = plan_record(args.shards)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic: sort_keys, no timestamp, no run identity. Re-running rewrites the same bytes.
    out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8", newline="\n")
    print(f"SHARD PLAN OK — {rec['pool_cap']} problems x k={rec['k']} = "
          f"{rec['proof']['n_completions']} completions over {rec['n_shards']} shards")
    for s in rec["shards"]:
        print(f"  shard {s['id']}: pool[{s['pool_index_range'][0]}:{s['pool_index_range'][1]}] "
              f"{s['n_problems']} problems, {s['n_completions']} completions, "
              f"ids sha256 {s['prompt_ids_sha256'][:12]}..")
    print("  proof   : union==pool, pairwise disjoint, pinned order preserved, "
          f"eval intersection 0 of {rec['proof']['eval_ids_n']}")
    print(f"  POOL_CAP {rec['pool_cap']} and the pinned selection are UNCHANGED. wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
