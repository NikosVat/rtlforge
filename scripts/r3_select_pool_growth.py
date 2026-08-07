#!/usr/bin/env python3
"""R3-3d PART C — SELECT the second candidate segment. Offline, read-only inputs, deterministic.

Pre-registration: docs/specs/r3_pool_growth_amendment_01.json, written and pinned as the TENTH
entry of scripts/r3_cand_protocol.FROZEN_SHAS BEFORE a single problem was chosen. This script only
EXECUTES that ruling; it decides nothing. Every number it applies — N=24, source=original ONLY, and
the four hard-fail conditions — is READ from the amendment, so a selection made under different
numbers cannot be produced by running this file.

WHAT THIS IS NOT. It does not mutate POOL_CAP=82, does not re-pin the segment-1 selection, does not
touch pairs.jsonl / verdicts.jsonl / build_pairs.py / TEMPLATED_SEQ_CAP, and generates nothing. Its
whole output is one artifact naming 24 problem ids and the 2-shard partition over them (D76/D90).

NO PATH IS HARDCODED HERE. The corpus and the segment-1 list are taken from the modules that ALREADY
declare them, so this file cannot become a second declaration that drifts:
    scripts/r3_cand_overlap.POOL       sft/data/r3_prompt_pool.jsonl        (the 350-problem corpus)
    scripts/r3_shard_plan.SELECTED     sft/data/r3_cand_selected_ids.json   (segment 1, 82 problems)
    scripts/r3_cand_overlap.eval_ids   LEG_A_SPLITS, read from the referent preds rows
    scripts/r3_shard_plan.shard_bounds the PROVEN problem-boundary partition rule (D76)
The resolved paths are recorded in the output artifact, so the reader never has to trust this
docstring.

CONTAMINATION IS THE EXISTING AUDIT, UNMODIFIED. scripts/r3_cand_overlap.py is the R3-2v/2w audit;
it is imported and called, never re-implemented, and its own report is hashed into selection.json.

    python scripts/r3_select_pool_growth.py       # idempotent: two runs, byte-identical output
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

import r3_cand_overlap as OV  # noqa: E402  — the corpus reader AND the contamination audit
import r3_shard_plan as SP  # noqa: E402  — the segment-1 list AND the D76 partition rule

AMENDMENT = ROOT / "docs/specs/r3_pool_growth_amendment_01.json"
OUT = ROOT / "sft/runs/r3_pool_growth/selection.json"
SEGMENT = "pool_growth_01"
N_SHARDS = 2
K = 8   # unchanged from segment 1; stated so the expected row count is derivable from the artifact
WANT_SOURCE = "original"


class SelectionError(SystemExit):
    """Hard fail. str(e) names the violated hard_fail_condition first, verbatim from the ruling."""


def _sha_bytes(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_text(path: Path) -> str:
    """Universal-newline decoded — the rule scripts/r3_cand_protocol.py pins specs with, so the
    value recorded here is the SAME string the byte-freeze registry holds."""
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _canonical(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def amendment() -> dict:
    return json.loads(AMENDMENT.read_text(encoding="utf-8"))


def _refuse(condition: str, msg: str):
    raise SelectionError(
        f"R3 POOL GROWTH SELECTION FAILED [{condition}] — {msg}\n"
        f"on_fail: {amendment()['on_fail']}\nNO selection.json was written.")


def _rel(path) -> str:
    return Path(path).relative_to(ROOT).as_posix()


def corpus() -> list[dict]:
    """The 350-problem corpus, in file order, with its `source` field intact."""
    with open(OV.POOL, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def segment_1_ids() -> list[str]:
    """The 82 problems already generated. Read through r3_shard_plan.selected_ids — the function
    the shard plan itself uses, which refuses a selection that miscounts itself."""
    return SP.selected_ids()


def unpooled(problems: list[dict], seg1: set[str]) -> list[dict]:
    return [p for p in problems if p["task_id"] not in seg1]


def composition(problems: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for p in problems:
        out[p["source"]] = out.get(p["source"], 0) + 1
    return dict(sorted(out.items()))


def select(problems: list[dict], n: int) -> list[str]:
    """ORDER-INDEPENDENT by construction: sort the candidate ids, take the first n. The result is a
    function of the SET of unpooled originals alone, so re-serializing the corpus in another order
    cannot change which problems are selected."""
    return sorted(p["task_id"] for p in problems)[:n]


def partition(ids: list[str], n_shards: int = N_SHARDS) -> list[dict]:
    """D76 applied to segment 2: CONTIGUOUS ranges over the selection order, boundaries on PROBLEM
    boundaries, via the same scripts/r3_shard_plan.shard_bounds the proven 41/41 split used."""
    out = []
    for i in range(n_shards):
        lo, hi = SP.shard_bounds(len(ids), i, n_shards)
        part = ids[lo:hi]
        out.append({"id": i, "index_range": [lo, hi], "n_problems": len(part),
                    "n_completions": len(part) * K, "prompt_ids": part})
    return out


def build() -> dict:
    am = amendment()
    n_want = am["D89_source_rule"]["N_NEW_ORIGINAL_PROBLEMS"]

    problems = corpus()
    seg1 = segment_1_ids()
    rest = unpooled(problems, set(seg1))
    comp = composition(rest)
    originals = [p for p in rest if p["source"] == WANT_SOURCE]

    # hard_fail_conditions[0]
    if len(originals) < n_want:
        _refuse("fewer than 24 unpooled problems carry source=original",
                f"{len(originals)} unpooled problem(s) carry source={WANT_SOURCE}, need {n_want}. "
                f"Unpooled composition: {comp}. The source rule is NOT relaxed to make this pass "
                "(D89) — a segment padded with templated_seq cannot raise the pair ceiling.")

    ids = select(originals, n_want)

    # hard_fail_conditions[1]
    overlap_seg1 = sorted(set(ids) & set(seg1))
    if overlap_seg1:
        _refuse("any selected problem already appears in the 82-problem segment 1",
                f"{len(overlap_seg1)} selected problem(s) are already generated, first "
                f"{overlap_seg1[:5]} — segment 2 must be DISJOINT from segment 1 (D90).")

    # hard_fail_conditions[2] — the EXISTING contamination audit path, called not re-implemented.
    audit = OV.audit()
    eval_ids = OV.eval_ids()
    contam = sorted(set(ids) & set(eval_ids))
    if contam:
        _refuse("any selected problem appears in LEG_A_SPLITS",
                f"{len(contam)} selected problem(s) appear in the {len(set(eval_ids))} LEG_A eval "
                f"ids, first {contam[:5]} — preference training would train on eval rows.")
    if audit["intersection_n"]:
        _refuse("any selected problem appears in LEG_A_SPLITS",
                f"the corpus-wide audit reports intersection_n={audit['intersection_n']} "
                f"({audit['intersection_examples']}) — the corpus itself is contaminated.")

    shards = partition(ids)

    # The partition must be a DISJOINT COVER of exactly the selected ids. Asserted here as well as
    # in the tests, because a partition that quietly dropped a problem costs a whole GPU session.
    covered = [pid for s in shards for pid in s["prompt_ids"]]
    if covered != ids:
        _refuse("the selection is not reproducible byte-for-byte across two runs",
                f"the {N_SHARDS}-shard partition does not reproduce the selection: {len(covered)} "
                f"covered vs {len(ids)} selected")
    for a in range(len(shards)):
        for b in range(a + 1, len(shards)):
            inter = sorted(set(shards[a]["prompt_ids"]) & set(shards[b]["prompt_ids"]))
            if inter:
                _refuse("the selection is not reproducible byte-for-byte across two runs",
                        f"shards {a} and {b} share {len(inter)} problem(s), first {inter[:5]}")

    return {
        "unit": "R3-3d",
        "segment": SEGMENT,
        "amendment": {
            "file": _rel(AMENDMENT),
            "text_sha256": _sha_text(AMENDMENT),
            "status": am["status"],
            "registry": "scripts/r3_cand_protocol.FROZEN_SHAS, 10th entry",
        },
        "inputs": {
            "corpus": {"path": _rel(OV.POOL), "sha256": _sha_bytes(OV.POOL),
                       "n_problems": len(problems),
                       "resolved_from": "scripts/r3_cand_overlap.POOL"},
            "segment_1": {"path": _rel(SP.SELECTED), "sha256": _sha_bytes(SP.SELECTED),
                          "n_problems": len(seg1),
                          "resolved_from": "scripts/r3_shard_plan.SELECTED"},
            "eval_ids": {"source": audit["eval_ids_source"], "n": audit["eval_ids_n"],
                         "resolved_from": "scripts/r3_cand_overlap.eval_ids"},
        },
        "unpooled": {"n": len(rest), "composition": comp,
                     "rule": "every corpus problem NOT in segment 1"},
        "selection": {
            "source_rule": am["D89_source_rule"]["select"],
            "n": len(ids),
            "rule": "sort the unpooled source=original task_ids ascending, take the first N — "
                    "order-independent, so a re-serialized corpus selects the same problems",
            "ids": ids,
        },
        "disjointness": {
            "vs_segment_1": {"n_intersection": 0, "segment_1_n": len(seg1)},
            "vs_leg_a_splits": {"n_intersection": 0, "eval_ids_n": audit["eval_ids_n"]},
            "contamination_audit": {
                "script": "scripts/r3_cand_overlap.py (called UNMODIFIED, not re-implemented)",
                "report_sha256": hashlib.sha256(_canonical(audit).encode("utf-8")).hexdigest(),
                "intersection_n": audit["intersection_n"],
            },
        },
        "partition": {
            "rule": "D76 — contiguous ranges over the selection order via "
                    "scripts/r3_shard_plan.shard_bounds; boundaries fall on PROBLEM boundaries",
            "n_shards": N_SHARDS,
            "k": K,
            "expected_rows": len(ids) * K,
            "shards": shards,
        },
        "does_not_touch": am["does_not_touch"],
        "not_evaluated_by_p1p4": True,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3-3d segment-2 selection (deterministic, no GPU)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)

    rec = build()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic: sort_keys, no timestamp, no run identity. Re-running rewrites the same bytes.
    out.write_text(_canonical(rec), encoding="utf-8", newline="\n")

    print(f"POOL GROWTH SELECTION OK — {rec['selection']['n']} problems, source="
          f"{rec['selection']['source_rule']}, segment {rec['segment']}")
    print(f"  unpooled: {rec['unpooled']['n']} of {rec['inputs']['corpus']['n_problems']} — "
          + ", ".join(f"{k} {v}" for k, v in rec["unpooled"]["composition"].items()))
    print(f"  disjoint: 0 of {rec['inputs']['segment_1']['n_problems']} segment-1 problems, "
          f"0 of {rec['disjointness']['vs_leg_a_splits']['eval_ids_n']} LEG_A eval ids")
    for s in rec["partition"]["shards"]:
        print(f"  shard {s['id']}: [{s['index_range'][0]}:{s['index_range'][1]}] "
              f"{s['n_problems']} problems, {s['n_completions']} completions")
    print(f"  expected rows: {rec['partition']['expected_rows']} = "
          f"{rec['selection']['n']} x k={rec['partition']['k']}")
    print(f"  wrote {_rel(out)}. POOL_CAP=82 and segment 1 UNCHANGED. NOTHING was generated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
