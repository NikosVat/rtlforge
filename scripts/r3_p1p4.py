#!/usr/bin/env python3
"""R3-2t — the R3 ARM evaluator: ingest -> grade-shape -> P1-P4 verdict. FROZEN BEFORE THE DATA.

Committed while NO arm row exists, after docs/specs/r3_arm_artifact_spec_v1.md pre-registered the
contract it enforces. That ordering is the whole point: a stop rule written once the numbers are
visible is not a stop rule.

THIS MODULE DEFINES NOTHING. Every threshold and every term is IMPORTED from the frozen
pre-registration and re-used as-is:

  P1  public pass@1 > the MEASURED same-load-config baseline AND McNemar exact two-sided
      p < P1_ALPHA (0.05)                                     -> sft/eval/r3_verdict.py
  P2  of the problems the BASE passes, the arm may break at most P2_MAX_BASE_BREAKS (2). A
      "break" is exactly `c`: a public problem with base _attempted_pass True and arm
      _attempted_pass False, where _attempted_pass = functional_pass AND NOT abstained.
  P3  held drop <= P3_MAX_HELD_DROP (1)
  P4  probe pass@1 - public pass@1 >= P4_MEMO_FLAG_DELTA (0.20). FLAGS, never fails.

  PASS = P1 AND P2 AND P3.  (D59: thresholds UNCHANGED in both protocol branches.)

The exact-McNemar primitive stays sft.eval.r2f_stats.mcnemar_exact (stdlib math.comb; two-sided
p = min(1, 2 * P[X <= min(b,c)]) with X ~ Binom(b+c, 0.5), and p = 1.0 when b+c == 0), reached
through r3_verdict.verdict(). Re-implementing it here would create the second copy
r3_p1_protocol.py forbids in as many words.

Stdlib only, so it runs inside the hermetic R0 image: argparse/json/sys/pathlib here, and every sft
module it imports is stdlib-only too.

WHAT THIS MODULE ADDS, and it is only these four things:
  1. ARM INGEST against the pre-registered contract — HARD-FAIL / NO-REPAIR (D60).
  2. GRADE SHAPE — the arm grade must be grade_r2f-shaped and cover exactly the ingested ids.
  3. A BASE-REFERENT GUARD — the base numbers are READ from grade_base_4bit.json, never hardcoded,
     and the run refuses unless they read back EXACTLY 46/155, 6/12, 8/30 (D64).
  4. The protocol read through r3_screen_audit.require_certified_selection() — the ONLY sanctioned
     reader of the selection file. This module never names that file, let alone opens it — the
     single-reader rule is pinned by a test in tests/test_r3_screen_audit.py that greps every
     module under sft/ and scripts/, so naming it here would itself fail the gate.

    python scripts/r3_p1p4.py --arm-preds P --arm-grade G [--base-grade B] [--out O]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sft.eval import r3_p1_protocol as P  # noqa: E402
from sft.eval import r3_screen_audit as A  # noqa: E402
from sft.eval import r3_verdict as V  # noqa: E402
from sft.r3_config import R3_ARM_LEG  # noqa: E402  — the single source for the arm's leg label

SCHEMA_INSUFFICIENT = "SCHEMA_INSUFFICIENT"

# The base@4bit referent, EXACT & FINAL (D64). NOT the source of the numbers — the numbers are read
# out of the grade artifact; this is what that read must REPRODUCE. A mismatch means the referent
# moved under us, which invalidates every comparison downstream, so it is a hard fail, not a warning.
BASE_EXPECTED = {"public": (46, 155), "held": (6, 12), "probe": (8, 30)}

# Contract §2 and §5 (docs/specs/r3_arm_artifact_spec_v1.md).
LEG_A_KEYS = ("completion", "id", "leg", "load_config", "split")
ROW_KEYS = tuple(sorted(LEG_A_KEYS + A.RUN_FIELDS))
SPLIT_COUNTS = {"public": 155, "held": 12, "probe": 30}
ARM_ROWS = sum(SPLIT_COUNTS.values())          # 197


def _fail(msg: str):
    raise SystemExit(f"R3 P1-P4 FAIL — {msg}")


def _refuse(msg: str):
    """Contract §4. The ONLY outcome for a non-conforming artifact: refuse the whole thing."""
    raise SystemExit(
        f"R3 ARM INGEST {SCHEMA_INSUFFICIENT} — {msg}\n"
        "REFUSING: no partial grade, no repair, no back-derived field (D60). An artifact that "
        "cannot answer the question is not a weaker answer, it is no answer. RERUN under a "
        "conforming kernel.")


# ---------------------------------------------------------------- 1. ARM INGEST (hard-fail)
def leg_a_reference() -> list[dict]:
    """Leg A's 197 rows IN EMISSION ORDER — the id set AND order the arm must equal (contract §5)."""
    rows = [r for r in P._read_jsonl(P.BASELINE_PREDS) if r.get("leg") == P.LEG_A]
    if len(rows) != ARM_ROWS:
        _fail(f"Leg A reference has {len(rows)} rows, expected {ARM_ROWS} — the referent moved")
    return rows


def uniform_load_config(rows, what: str) -> dict:
    """The ONE load config a set of preds rows was produced under — MEASURED, not reconstructed.

    R3-2t finding: load parity cannot be taken from the GRADE artifacts. grade_base_4bit.json
    records no load_config at all (its only blocks are `config_check`, which carries decode, and
    `splits`), so r3_verdict.assert_baseline_comparable would abort on 'LOAD CONFIG MISSING' before
    computing anything — and that artifact's sha is in r3_p1_protocol.IMMUTABLE_SHAS, so it cannot
    be re-graded to add one. The value is not missing, only recorded elsewhere: every PREDS row
    carries the config DERIVED from the loaded model (kernel_r3.derive_load_config). Reading it
    there keeps the parity check on MEASURED values; substituting R3_ARM_LOAD_CONFIG for a
    missing record would be inference dressed as measurement, which is the D54 loophole."""
    seen = {json.dumps(r.get("load_config"), sort_keys=True) for r in rows}
    if len(seen) != 1:
        _fail(f"{what} rows record {len(seen)} distinct load_configs — one run is one load")
    cfg = json.loads(seen.pop())
    if cfg is None:
        _fail(f"{what} rows record no load_config; parity cannot be verified (R3-2d)")
    return cfg


def ingest_arm(arm_preds_path, reference=None) -> dict:
    """Verify the arm artifact against the PRE-REGISTERED contract. HARD-FAIL / NO-REPAIR.

    Order matters: schema first (can this file answer the question at all?), then identity (is it
    one run?), then coverage (is it the right 197 tasks in the right order?)."""
    path = Path(arm_preds_path)
    if not path.exists():
        _refuse(f"{path.name} does not exist — there is no arm artifact to ingest.")
    rows = P._read_jsonl(path)
    if not rows:
        _refuse(f"{path.name} has no rows.")

    # a. every row carries the full per-run stamp, non-empty (contract §2)
    unstamped = sorted({k for r in rows for k in A.RUN_FIELDS if r.get(k) in (None, "")})
    if unstamped:
        _refuse(f"rows are missing or empty on the per-run field(s) {unstamped}. Without a run "
                "stamp on EVERY row, a genuine run and a copy of Leg A are the same file.")

    # b. exact key set — the referent's schema PLUS the stamps, nothing else
    keys = tuple(sorted({k for r in rows for k in r}))
    if keys != ROW_KEYS:
        _refuse(f"row key set is {list(keys)}, contract requires exactly {list(ROW_KEYS)} "
                f"(added={sorted(set(keys) - set(ROW_KEYS))}, "
                f"missing={sorted(set(ROW_KEYS) - set(keys))}).")

    # c. one file is one execution, therefore one run_id
    run_ids = sorted({r["run_id"] for r in rows})
    if len(run_ids) != 1:
        _refuse(f"{len(run_ids)} distinct run_ids {run_ids} — rows from more than one run have "
                "been merged.")

    # d. the arm's leg label, from the single source
    legs = sorted({r["leg"] for r in rows})
    if legs != [R3_ARM_LEG]:
        _refuse(f"leg label(s) {legs}, expected exactly [{R3_ARM_LEG!r}].")

    # e. id set AND order equal Leg A's, and the splits are 155/12/30 (contract §5)
    ref = reference if reference is not None else leg_a_reference()
    want_ids, got_ids = [r["id"] for r in ref], [r["id"] for r in rows]
    if set(got_ids) != set(want_ids):
        _refuse(f"id SET differs from Leg A's {ARM_ROWS} (only_in_arm="
                f"{sorted(set(got_ids) - set(want_ids))[:10]}, only_in_leg_a="
                f"{sorted(set(want_ids) - set(got_ids))[:10]}).")
    if got_ids != want_ids:
        first = next(i for i, (g, w) in enumerate(zip(got_ids, want_ids)) if g != w)
        _refuse(f"id ORDER differs from Leg A's emission order; first divergence at index {first} "
                f"(arm={got_ids[first]!r}, leg_a={want_ids[first]!r}). set=True order=False is a "
                "FAIL, not a warning.")
    counts = {s: sum(1 for r in rows if r["split"] == s) for s in SPLIT_COUNTS}
    if counts != SPLIT_COUNTS:
        _refuse(f"split counts {counts}, contract requires {SPLIT_COUNTS}.")

    return {"n": len(rows), "run_id": run_ids[0], "leg": R3_ARM_LEG, "ids": got_ids,
            "split_counts": counts, "same_set": True, "same_order": True,
            "row_keys": list(ROW_KEYS), "load_config": uniform_load_config(rows, "arm"),
            "leg_a_load_config": uniform_load_config(ref, "Leg A")}


# ---------------------------------------------------------------- 2. GRADE SHAPE
def check_grade_shape(grade: dict, ingested: dict, *, name="arm grade") -> dict:
    """grade_r2f's nested shape, covering EXACTLY the ingested ids per split. No grading happens
    here — this asserts the SHAPE the offline verifier must have produced."""
    by_split: dict[str, list[str]] = {s: [] for s in SPLIT_COUNTS}
    for split in SPLIT_COUNTS:
        problems = V._problems(grade, split)
        if not problems:
            _fail(f"{name} has no {split!r} split problems — grade_r2f shape expected "
                  "(splits.<split>.problems[])")
        for p in problems:
            if "id" not in p or "functional_pass" not in p:
                _fail(f"{name} {split!r} has a problem row without id/functional_pass: {sorted(p)}")
            by_split[split].append(p["id"])
    graded = sorted(i for ids in by_split.values() for i in ids)
    if graded != sorted(ingested["ids"]):
        _fail(f"{name} covers {len(graded)} ids but the ingested arm has "
              f"{len(ingested['ids'])} — the grade does not describe this artifact")
    return {"n_graded": len(graded), "per_split": {s: len(ids) for s, ids in by_split.items()}}


# ---------------------------------------------------------------- 3. BASE-REFERENT GUARD
def base_counts(grade: dict) -> dict[str, tuple[int, int]]:
    """(passes, attempted) per split, READ from the grade artifact. Never hardcoded."""
    out = {}
    for split in BASE_EXPECTED:
        attempted = [p for p in V._problems(grade, split) if not p.get("abstained")]
        out[split] = (sum(1 for p in attempted if p["functional_pass"]), len(attempted))
    return out


def assert_base_referent(grade: dict) -> dict:
    """base@4bit is EXACT & FINAL (D64): 46/155 public, 6/12 held, 8/30 probe. Anything else means
    the referent moved, and every downstream comparison would be against a different baseline."""
    got = base_counts(grade)
    bad = {s: {"expected": list(BASE_EXPECTED[s]), "read": list(got[s])}
           for s in BASE_EXPECTED if got[s] != BASE_EXPECTED[s]}
    if bad:
        _fail(f"BASE REFERENT MISMATCH {bad} — grade_base_4bit.json no longer reads 46/155, 6/12, "
              "8/30. base@4bit is EXACT & FINAL (D64); do not re-measure it and do not proceed.")
    return {s: {"pass": p, "n": n} for s, (p, n) in got.items()}


# ---------------------------------------------------------------- 4. the protocol boundary
def certified_protocol() -> dict:
    """Read the selection through the ONLY sanctioned reader. The selection file is never opened
    directly here — require_certified_selection() hard-fails unless the screen audit reads
    INDEPENDENT_PROVENANCED (contract §6)."""
    sel = A.require_certified_selection()
    if sel.get("label") != P.DETERMINISTIC_4BIT:
        _fail(f"the certified screen selected {sel.get('label')!r} -> protocol "
              f"{sel.get('protocol', {}).get('protocol')!r}. This evaluator implements "
              "(a) SINGLE-RUN-VALID only; protocol (b) needs k=3 replicates.")
    return sel


# ---------------------------------------------------------------- the run
def evaluate(arm_preds_path, arm_grade_path, base_grade_path=None, *,
             templated_seq_share=None, require_protocol=True) -> dict:
    base = V.load_grade(Path(base_grade_path or P.GRADE_A))
    arm = V.load_grade(arm_grade_path)

    protocol = certified_protocol() if require_protocol else None
    ingested = ingest_arm(arm_preds_path)
    shape = check_grade_shape(arm, ingested)
    referent = assert_base_referent(base)
    # REFUSE before computing anything if the two runs are not load-config comparable (D39). Read
    # off the PREDS rows, where the config was MEASURED — see uniform_load_config for why the grade
    # artifacts cannot answer this. Same primitive r3_verdict uses, no second implementation.
    from sft.eval.grade_r2f import assert_load_parity
    parity = assert_load_parity(ingested["leg_a_load_config"], ingested["load_config"],
                                a_name="base@4bit_leg_a_preds", b_name="r3_arm_preds")

    res = V.verdict(base, arm, templated_seq_share=templated_seq_share)   # FROZEN, not re-derived
    res["load_config_parity"] = parity
    res["unit"] = "R3-2t"
    res["arm_ingest"] = {k: v for k, v in ingested.items() if k != "ids"}
    res["arm_grade_shape"] = shape
    res["base_referent_read"] = referent
    res["protocol"] = protocol.get("protocol") if protocol else "NOT CHECKED (--no-protocol-check)"
    return res


def _print(res: dict) -> None:
    p1, p2 = res["P1_public_beats_baseline_significantly"], res["P2_non_target_regression"]
    p3, p4 = res["P3_heldout_regression_guard"], res["P4_memorization_diagnostic"]
    print(f"R3 P1-P4 — {'PASS' if res['pass'] else 'CLOSE'}")
    print(f"  ingest : {res['arm_ingest']['n']} rows, run_id {res['arm_ingest']['run_id']}, "
          f"splits {res['arm_ingest']['split_counts']}")
    print(f"  P1 {'ok ' if p1['ok'] else 'FAIL'}: arm {p1['r3_pass_at_1']} vs base "
          f"{p1['base_pass_at_1']}, b={p1['mcnemar_b_fixed']} c={p1['mcnemar_c_broken']}, "
          f"p={p1['mcnemar_p_two_sided']} (alpha {p1['alpha']})")
    print(f"  P2 {'ok ' if p2['ok'] else 'FAIL'}: {p2['base_passing_broken']} base-passing broken "
          f"(max {p2['max_allowed']})")
    print(f"  P3 {'ok ' if p3['ok'] else 'FAIL'}: held drop {p3['held_drop']} "
          f"(max {p3['max_allowed']})")
    print(f"  P4 {'FLAG' if p4['flag'] else 'ok '}: delta {p4['delta']} "
          f"(flag at >= {p4['flag_threshold']}) — diagnostic, never a gate")
    print(f"  {res['decision_rule']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3 arm ingest + frozen P1-P4 verdict")
    ap.add_argument("--arm-preds", required=True, help="the arm's JSONL rows")
    ap.add_argument("--arm-grade", required=True, help="the arm's grade_r2f-shaped grade JSON")
    ap.add_argument("--base-grade", default=None, help=f"default: {P.GRADE_A.name}")
    ap.add_argument("--templated-seq-share", type=float, default=None)
    ap.add_argument("--out", default=None, help="write the verdict JSON here (default: stdout only)")
    ap.add_argument("--no-protocol-check", action="store_true",
                    help="skip require_certified_selection() — PREFLIGHT/FIXTURE USE ONLY")
    args = ap.parse_args(argv)

    res = evaluate(args.arm_preds, args.arm_grade, args.base_grade,
                   templated_seq_share=args.templated_seq_share,
                   require_protocol=not args.no_protocol_check)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8", newline="\n")
        print(f"  wrote {out}")
    _print(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
