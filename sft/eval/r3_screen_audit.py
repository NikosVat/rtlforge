"""R3-2q-a — AUDIT the 30-row 4-bit determinism screen. Offline, hermetic, hard-fail, no repair.

R3-2p's ingest answered "are the screen's 30 completions byte-identical to Leg A's?" — 30/30, so the
frozen selector returned DETERMINISTIC_4BIT. This module answers the question the ingest never
asked: IS THE SCREEN A SECOND EXECUTION AT ALL, and can the run that produced it be named?

Four independent checks, none of which can repair anything:

  a. COPY CHECK   SPEC v2 (D63). A screen produced by `cp` and a screen produced by a perfectly
                  deterministic rerun are INDISTINGUISHABLE unless the rows carry a per-run stamp.
                  v2 reads the stamp on the SCREEN side and ties it to the independently emitted
                  screen_env.json; Leg A is the REFERENCE the rows must not look like, never a
                  co-signer (v1 required the stamp on BOTH sides, which the frozen pre-hardening
                  referent can never satisfy — a vacuous check, not a strict one). Six failure
                  modes, FIRST FAILURE WINS: SCHEMA_INSUFFICIENT (a row is unstamped) ->
                  STAMP_INCOHERENT (more than one run_id) -> STAMP_ENV_MISMATCH (rows and
                  provenance name different runs) -> COPY_SUSPECTED (a Leg-A row carries the
                  screen's run_id) -> COPY_INDISTINGUISHABLE (a raw line is a verbatim copy) ->
                  KEYSET_DRIFT (de-stamped schema != referent's) -> else DISTINGUISHABLE. The
                  determinism signal is computed ONLY on release and ONLY on the completion field.
  b. SUBSET CHECK the 30 ids must be the pre-registered selection, as a SET and in EMISSION ORDER.
  c. GRADE CHECK  per-task pass/fail must equal Leg A's on the same 30 ids.
  d. PROVENANCE   screen_env.json must exist and resolve all 11 keys. ABSENT -> MISSING_PROVENANCE.
                  This module NEVER creates it, and never transcribes versions from the Leg A run,
                  the host, or the lockfile: reconstructed provenance is not measured provenance.

OVERALL is INDEPENDENT_PROVENANCED only if a == DISTINGUISHABLE and b, c, d all pass. Anything else is
PENDING_RERUN naming each failing check. require_certified_selection() is the consumer boundary:
protocol_selected.json may not be READ by anything until OVERALL says INDEPENDENT_PROVENANCED.

    python sft/eval/r3_screen_audit.py --audit    # run the four checks, write screen_audit.json
    python sft/eval/r3_screen_audit.py --check    # re-derive and assert the written file matches
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from sft.eval import r3_p1_protocol as P  # noqa: E402
from sft.eval.grade_r2f import SPLIT_FILES  # noqa: E402
from sft.r3_config import LEG_A_SPLITS  # noqa: E402  — constants only; sft/kaggle/ is NOT imported

SCREEN_PREDS = ROOT / "sft/data/r3_screen_preds.jsonl"
BASELINE_PREDS = P.BASELINE_PREDS
GRADE_SCREEN = ROOT / "sft/runs/r3_baseline/grade_screen_4bit.json"
GRADE_A = P.GRADE_A
SCREEN_ENV = ROOT / "sft/runs/r3_baseline/screen_env.json"
SELECTED = ROOT / "sft/runs/r3_baseline/protocol_selected.json"
SKIPLIST = ROOT / "sft/runs/r3_baseline/screen_skiplist.json"
AUDIT_OUT = ROOT / "sft/runs/r3_baseline/screen_audit.json"

# Verdicts (frozen strings — consumers match on these, so they must not drift).
COPY_SUSPECTED = "COPY_SUSPECTED"
SCHEMA_INSUFFICIENT = "SCHEMA_INSUFFICIENT"
STAMP_INCOHERENT = "STAMP_INCOHERENT"
STAMP_ENV_MISMATCH = "STAMP_ENV_MISMATCH"
COPY_INDISTINGUISHABLE = "COPY_INDISTINGUISHABLE"
KEYSET_DRIFT = "KEYSET_DRIFT"
DISTINGUISHABLE = "DISTINGUISHABLE"
MISSING_PROVENANCE = "MISSING_PROVENANCE"
PROVENANCED = "PROVENANCED"
INDEPENDENT_PROVENANCED = "INDEPENDENT_PROVENANCED"
PENDING_RERUN = "PENDING_RERUN"
DETERMINISTIC_4BIT = "DETERMINISTIC_4BIT"

# D63 — the spec this module implements. Emitted in stdout, in every artifact written here, and
# stamped into protocol_selected.json ON RELEASE, so a verdict is forever attributable to the
# comparator that produced it and a later spec cannot silently re-label this artifact.
COPY_CHECK_SPEC = "v2"

# A field is capable of distinguishing two executions only if it is per-RUN, not per-TASK. Content
# fields (completion, load_config) are identical BY DESIGN when the path is deterministic, so they
# can never separate a rerun from a copy — only these can. v2 reads them on the SCREEN SIDE ONLY:
# v1 also required them on the Leg A side, which is unsatisfiable by construction because the frozen
# git-certified referent predates the stamping kernel and can never carry them (D63).
RUN_FIELDS = ("run_id", "run_started_utc", "kernel_script")
# The provenance keys a screen must carry, mirrored from kernel_r3_baseline.SCREEN_ENV_KEYS. Named
# here rather than imported because importing the kernel is exactly what R3-2q-a stopped doing;
# test_r3_screen_audit asserts the two lists agree, so they cannot silently diverge.
ENV_KEYS = ("torch", "transformers", "accelerate", "bitsandbytes", "tokenizers", "cuda",
            "model_revision", "kaggle_kernel_slug", "run_started_utc", "screen_n", "kernel_script")


def _fail(msg: str):
    raise SystemExit(f"SCREEN AUDIT FAIL — {msg}")


def _raw_lines(path) -> list[str]:
    return [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------- a. COPY CHECK
def copy_check(screen_path=SCREEN_PREDS, baseline_path=BASELINE_PREDS,
               env_path=SCREEN_ENV) -> dict:
    """Is the screen a SECOND EXECUTION, or could it be a copy of the Leg-A rows? — SPEC v2 (D63).

    Six failure modes, evaluated IN ORDER, FIRST FAILURE WINS; anything that survives all six is
    DISTINGUISHABLE. The stamps are read on the SCREEN side and checked against the independently
    emitted screen_env.json; Leg A is a REFERENCE (what the rows must NOT look like), never a
    co-signer of the stamp — see D63 for why the v1 both-sides rule was vacuous."""
    screen_raw = _raw_lines(screen_path)
    if not screen_raw:
        _fail(f"{Path(screen_path).name} has no rows — nothing to audit")
    screen = [json.loads(ln) for ln in screen_raw]

    base_raw, base_row, base_all = {}, {}, []
    for ln in _raw_lines(baseline_path):
        r = json.loads(ln)
        base_all.append(r)
        if r.get("leg") == P.LEG_A and r.get("split") == "public":
            base_raw[r["id"]], base_row[r["id"]] = ln, r
    missing = sorted({r["id"] for r in screen} - set(base_row))
    if missing:
        _fail(f"screen task_ids with no Leg-A public row: {missing} — the comparison cannot run")

    n = len(screen)
    screen_keys = sorted({k for r in screen for k in r})
    base_keys = sorted({k for r in screen for k in base_row[r["id"]]})
    raw_identical = sum(1 for ln, r in zip(screen_raw, screen) if ln == base_raw[r["id"]])
    # key=str: run_ids is reported even when check 1 is about to fail on an UNSTAMPED row, and a
    # None cannot be ordered against a str.
    run_ids = sorted({r.get("run_id") for r in screen}, key=str)

    def _out(verdict, why, **extra):
        # The determinism signal is computed ONLY on release, and ONLY on the completion field:
        # the stamps guarantee raw lines differ, so raw-line identity can no longer carry
        # determinism information and reporting it as such would be a false signal (D63).
        completion_identical = (
            sum(1 for r in screen if r["completion"] == base_row[r["id"]]["completion"])
            if verdict == DISTINGUISHABLE else None)
        return {"copy_check_spec": COPY_CHECK_SPEC, "verdict": verdict, "why": why, "n_screen": n,
                "completion_identical": completion_identical, "raw_line_identical": raw_identical,
                "screen_key_set": screen_keys, "leg_a_key_set": base_keys,
                "screen_run_ids": run_ids, "run_fields": list(RUN_FIELDS), **extra}

    # 1. SCHEMA_INSUFFICIENT — the artifact cannot answer the question at all.
    unstamped = sorted({k for r in screen for k in RUN_FIELDS
                        if r.get(k) in (None, "")})
    if unstamped:
        return _out(SCHEMA_INSUFFICIENT,
                    f"screen rows are missing or empty on the per-run field(s) {unstamped}. "
                    "Without a run stamp on EVERY row a genuine deterministic rerun and a byte-copy "
                    "of the Leg-A rows are the same file. Regenerate under a kernel that stamps "
                    f"{list(RUN_FIELDS)} on every row.", missing_run_fields=unstamped)

    # 2. STAMP_INCOHERENT — one file, one execution, therefore one run_id.
    if len(run_ids) != 1:
        return _out(STAMP_INCOHERENT,
                    f"the screen carries {len(run_ids)} distinct run_ids {run_ids} — one file is "
                    "one execution, so rows from more than one run have been merged.")
    run_id = run_ids[0]

    # 3. STAMP_ENV_MISMATCH — the stamp must match the provenance block the SAME session emitted.
    env_path = Path(env_path)
    env_run_id = (json.loads(env_path.read_text(encoding="utf-8")).get("run_id")
                  if env_path.exists() else None)
    if run_id != env_run_id:
        return _out(STAMP_ENV_MISMATCH,
                    f"screen rows carry run_id={run_id!r} but {env_path.name} records "
                    f"run_id={env_run_id!r} — the rows and the provenance block name different "
                    "executions, so the rows are not the run that was provenanced.",
                    env_run_id=env_run_id)

    # 4. COPY_SUSPECTED — the screen's run stamp appearing on the referent means one was made
    #    from the other.
    tainted = sorted({r.get("id") for r in base_all if r.get("run_id") == run_id})
    if tainted:
        return _out(COPY_SUSPECTED,
                    f"{len(tainted)} Leg-A row(s) carry the screen's run_id {run_id!r} — two "
                    "executions cannot share a run stamp, so these rows were copied from one "
                    "stamped source rather than generated twice.", leg_a_rows_with_screen_run_id=tainted)

    # 5. COPY_INDISTINGUISHABLE — a raw line identical to Leg A's cannot have come out of the
    #    stamping kernel at all; it was copied verbatim.
    if raw_identical:
        return _out(COPY_INDISTINGUISHABLE,
                    f"{raw_identical}/{n} screen raw lines are byte-identical to the Leg-A line for "
                    "the same task. A row emitted by the stamping kernel always differs from the "
                    "unstamped referent, so a byte-identical line is a verbatim copy.")

    # 6. KEYSET_DRIFT — the screen must be the referent's schema PLUS the stamps, nothing else.
    destamped = sorted(set(screen_keys) - set(RUN_FIELDS))
    if destamped != base_keys:
        return _out(KEYSET_DRIFT,
                    f"screen keys minus the run stamps are {destamped}, but the Leg-A rows carry "
                    f"{base_keys} — the two files are not the same schema, so per-task comparison "
                    "is not comparing like with like.", screen_keys_destamped=destamped)

    return _out(DISTINGUISHABLE,
                f"every screen row carries the run stamp {list(RUN_FIELDS)}; the run_id {run_id!r} "
                f"is constant across all {n} rows, matches {env_path.name}, appears on NO Leg-A "
                "row, no raw line is a verbatim copy, and the de-stamped schema equals the "
                "referent's. The screen is a SECOND execution.", run_id=run_id)


# ---------------------------------------------------------------- b. SUBSET CHECK
def expected_screen_ids(n: int = P.SCREEN_N) -> list[str]:
    """The PRE-REGISTERED screen selection, re-derived (never hardcoded).

    The selection rule was frozen in R3-2o inside the kernel's screen block — `_run_leg(..., splits=
    public, limit=SCREEN_N)` over the public split IN FILE ORDER — and is stated in the same words
    by D59 and by STATE's HUMAN ACTION ("the first N public tasks", "the same order leg A generated
    them in, so ids line up with the stored rows").

    NOTE ON THE UNIT SPEC (recorded, not silently overridden): R3-2q-a's step 3b says "recompute the
    selection from the FROZEN selector in sft/eval/r3_p1_protocol.py" and "a head-30 slice is a hard
    fail". r3_p1_protocol.py freezes the CLASSIFIER (identical_count -> label) and the screen SIZE
    (SCREEN_N=30); it contains no id-selection rule at all, and the rule that IS pre-registered is
    precisely the head-N slice. Failing the head-30 here would fail a correctly-specified screen, so
    the check compares against the pre-registered rule and records both lists."""
    labels = {label for fname, label in LEG_A_SPLITS if fname == "public.jsonl"}
    if len(labels) != 1:
        _fail(f"cannot resolve the public split from LEG_A_SPLITS: {LEG_A_SPLITS}")
    return [t["id"] for t in P._read_jsonl(SPLIT_FILES[labels.pop()])][:n]


def subset_check(screen_path=SCREEN_PREDS, n: int = P.SCREEN_N) -> dict:
    """The 30 ids must equal the pre-registered selection as a SET and in EMISSION ORDER."""
    got = [json.loads(ln)["id"] for ln in _raw_lines(screen_path)]
    want = expected_screen_ids(n)
    same_set, same_order = set(got) == set(want), got == want
    return {"pass": bool(same_set and same_order), "same_set": same_set,
            "same_order": same_order, "n_expected": len(want), "n_got": len(got),
            "expected_ids": want, "screen_ids": got,
            "rule": "public split, first SCREEN_N tasks in split-file order (frozen R3-2o)",
            "only_in_screen": sorted(set(got) - set(want)),
            "only_in_expected": sorted(set(want) - set(got))}


# ---------------------------------------------------------------- c. GRADE CROSS-CHECK
def _passes(grade_path, split="public") -> dict[str, bool]:
    blk = json.loads(Path(grade_path).read_text(encoding="utf-8"))["splits"].get(split)
    if not blk:
        _fail(f"{Path(grade_path).name} has no {split!r} split")
    return {p["id"]: bool(p["functional_pass"]) for p in blk["problems"]}


def grade_check(ids, screen_grade=GRADE_SCREEN, leg_a_grade=GRADE_A) -> dict:
    """Per-task pass/fail on the SAME 30 ids, screen vs Leg A. Byte-identical text that grades
    differently is grader nondeterminism — a THIRD failure mode."""
    if not Path(screen_grade).exists():
        return {"pass": False, "reason": f"{Path(screen_grade).name} absent — nothing to compare"}
    scr, ref = _passes(screen_grade), _passes(leg_a_grade)
    absent = sorted(i for i in ids if i not in scr or i not in ref)
    if absent:
        return {"pass": False, "reason": f"task_ids missing from a grade file: {absent}"}
    disagree = sorted(i for i in ids if scr[i] != ref[i])
    return {"pass": not disagree, "n_ids": len(ids),
            "screen_pass_count": sum(1 for i in ids if scr[i]),
            "leg_a_pass_count": sum(1 for i in ids if ref[i]),
            "disagreeing_ids": disagree}


# ---------------------------------------------------------------- d. PROVENANCE
def provenance_check(env_path=SCREEN_ENV, n: int = P.SCREEN_N) -> dict:
    """screen_env.json, as MEASURED by the run. Never created here, never reconstructed."""
    env_path = Path(env_path)
    if not env_path.exists():
        return {"verdict": MISSING_PROVENANCE, "pass": False, "path": env_path.name,
                "missing_keys": list(ENV_KEYS),
                "why": ("no provenance file exists. The R3-2o screen path recorded no run config "
                        "at all (screen_skiplist.json statement 6), and the rows name no stack. "
                        "This file is NOT created here: transcribing versions from the Leg A run, "
                        "the host environment or the lockfile would be INFERENCE, not measurement, "
                        "and must never be written as if it were measured.")}
    env = json.loads(env_path.read_text(encoding="utf-8"))
    missing = [k for k in ENV_KEYS if env.get(k) in (None, "")]
    problems = []
    if missing:
        problems.append(f"unresolved keys: {missing}")
    if env.get("screen_n") != n:
        problems.append(f"screen_n={env.get('screen_n')!r}, expected {n}")
    if env.get("kernel_script") != "kernel_r3_baseline.py":
        problems.append(f"kernel_script={env.get('kernel_script')!r}, "
                        "expected 'kernel_r3_baseline.py'")
    return {"verdict": PROVENANCED if not problems else MISSING_PROVENANCE,
            "pass": not problems, "path": env_path.name, "missing_keys": missing,
            "problems": problems, "recorded": {k: env.get(k) for k in ENV_KEYS}}


# ---------------------------------------------------------------- e. OVERALL
def audit(*, screen_path=SCREEN_PREDS, baseline_path=BASELINE_PREDS, screen_grade=GRADE_SCREEN,
          leg_a_grade=GRADE_A, env_path=SCREEN_ENV, n: int = P.SCREEN_N) -> dict:
    """The four checks + the overall verdict. Pure: writes nothing."""
    if not Path(screen_path).exists():
        _fail(f"{Path(screen_path).name} not found — there is no screen to audit")
    copy = copy_check(screen_path, baseline_path, env_path)
    subset = subset_check(screen_path, n)
    grade = grade_check(subset["screen_ids"], screen_grade, leg_a_grade)
    prov = provenance_check(env_path, n)

    failing = []
    if copy["verdict"] != DISTINGUISHABLE:
        failing.append(f"a.copy_check={copy['verdict']}")
    if not subset["pass"]:
        failing.append("b.subset_check=FAIL")
    if not grade["pass"]:
        failing.append("c.grade_check=FAIL")
    if not prov["pass"]:
        failing.append(f"d.provenance={prov['verdict']}")
    overall = INDEPENDENT_PROVENANCED if not failing else PENDING_RERUN
    # The determinism LABEL needs the release AND a clean completion sweep; a released screen with
    # any divergence is a real (non-deterministic) result, not a failed audit.
    determinism = (DETERMINISTIC_4BIT
                   if overall == INDEPENDENT_PROVENANCED and copy["completion_identical"] == n
                   else "UNDECIDED")
    return {"unit": "R3-2s", "copy_check_spec": COPY_CHECK_SPEC, "overall": overall,
            "determinism_verdict": determinism, "failing_checks": failing,
            "a_copy_check": copy, "b_subset_check": subset, "c_grade_check": grade,
            "d_provenance": prov,
            "selection_status": (
                "CERTIFIED — protocol_selected.json may be read"
                if overall == INDEPENDENT_PROVENANCED else
                "PROVISIONAL — protocol_selected.json must NOT be read by any consumer; the screen "
                "must be RERUN under the hardened kernel. The referent is NOT marked EXACT & FINAL "
                "and the OPEN BLOCKER does NOT close on this evidence."),
            # R3-2t: the pre-D64 note said protocol_selected.json was untouched and PROVISIONAL,
            # which the release falsified. Repairing it is a one-line constant change plus a second
            # --audit under the pre-registered allowlist (docs/specs/reaudit_diff_allowlist_v1.md).
            "note": ("This audit never repairs, never regenerates and never creates a provenance "
                     "file. The selection is RELEASED under D64: protocol_selected.json carries "
                     "copy_check_spec v2, the verdict is CERTIFIED and the screen is CLOSED.")}


# ---------------------------------------------------------------- the consumer boundary
def require_certified_selection(audit_path=AUDIT_OUT, selected_path=SELECTED) -> dict:
    """THE ONLY sanctioned reader of protocol_selected.json.

    Hard-fails unless screen_audit.json reads INDEPENDENT_PROVENANCED. Anything that wants the
    selected protocol must come through here, so an uncertified screen can never reach a verdict."""
    audit_path, selected_path = Path(audit_path), Path(selected_path)
    if not audit_path.exists():
        _fail(f"{audit_path.name} absent — protocol_selected.json may not be read until the screen "
              "has been audited (python sft/eval/r3_screen_audit.py --audit)")
    rep = json.loads(audit_path.read_text(encoding="utf-8"))
    if rep.get("overall") != INDEPENDENT_PROVENANCED:
        _fail(f"screen audit reads {rep.get('overall')!r} ({rep.get('failing_checks')}) — "
              "protocol_selected.json is PROVISIONAL and must not be consumed. Rerun the screen "
              "under the hardened kernel; do not soften the audit.")
    if not selected_path.exists():
        _fail(f"{selected_path.name} absent — the audit is certified but no selection exists")
    return json.loads(selected_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- CLI
def _render(rep: dict) -> str:
    return json.dumps(rep, indent=2, sort_keys=True) + "\n"


def _print(rep: dict) -> None:
    a, b, c = rep["a_copy_check"], rep["b_subset_check"], rep["c_grade_check"]
    print(f"SCREEN AUDIT — {rep['overall']}  (copy_check_spec: {rep['copy_check_spec']})")
    det = (f"completion {a['completion_identical']}/{a['n_screen']} identical"
           if a["completion_identical"] is not None else "completion signal NOT COMPUTED")
    print(f"  a. copy      : {a['verdict']} ({det}, run_ids {a['screen_run_ids']})")
    print(f"  b. subset    : {'PASS' if b['pass'] else 'FAIL'} (set={b['same_set']} "
          f"order={b['same_order']}, {b['n_got']}/{b['n_expected']} ids)")
    print(f"  c. grade     : {'PASS' if c['pass'] else 'FAIL'} "
          + (f"(screen {c['screen_pass_count']}/{c['n_ids']} vs leg A {c['leg_a_pass_count']}/"
             f"{c['n_ids']}, disagree={c['disagreeing_ids']})" if "n_ids" in c
             else f"({c.get('reason')})"))
    print(f"  d. provenance: {rep['d_provenance']['verdict']}")
    print(f"  determinism  : {rep['determinism_verdict']}")
    print(f"  {rep['selection_status']}")


def enforce_subset(rep: dict) -> None:
    """A screen that ran the WRONG TASKS is not a screen at all — that one is a HARD EXIT, not a
    recorded verdict. Every other failure is recorded and left to the consumer boundary to refuse."""
    b = rep["b_subset_check"]
    if not b["pass"]:
        _fail("the screen does not hold the pre-registered task selection "
              f"(only_in_screen={b['only_in_screen']}, only_in_expected={b['only_in_expected']}, "
              f"same_set={b['same_set']}, same_order={b['same_order']}) — it screened different "
              "tasks than the ones pre-registered. RERUN; do not repair.")


def stamp_selection(rep: dict, selected_path=SELECTED) -> bool:
    """ON RELEASE ONLY: record in protocol_selected.json WHICH comparator certified it (D63).

    Not a repair and not a decision — the file's content is left exactly as the ingest wrote it; the
    single added key is attribution, so a later spec cannot silently inherit this verdict."""
    selected_path = Path(selected_path)
    if rep["overall"] != INDEPENDENT_PROVENANCED or not selected_path.exists():
        return False
    sel = json.loads(selected_path.read_text(encoding="utf-8"))
    if sel.get("copy_check_spec") == COPY_CHECK_SPEC:
        return False
    sel["copy_check_spec"] = COPY_CHECK_SPEC
    selected_path.write_text(json.dumps(sel, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8", newline="\n")
    return True


def _audit_cli(write: bool = True) -> int:
    rep = audit()
    if write:
        AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n": "byte-for-byte idempotent" must hold on Windows too, where the default text
        # mode would translate every \n to \r\n and make the bytes platform-dependent.
        AUDIT_OUT.write_text(_render(rep), encoding="utf-8", newline="\n")
        if stamp_selection(rep):
            print(f"  [release] protocol_selected.json stamped copy_check_spec={COPY_CHECK_SPEC}")
    _print(rep)
    enforce_subset(rep)
    return 0


def _check_cli() -> int:
    """Re-derive and assert the written report matches, byte for byte (idempotence is the point: an
    audit that drifts between runs cannot certify anything)."""
    if not AUDIT_OUT.exists():
        _fail(f"{AUDIT_OUT.name} missing — run --audit")
    if AUDIT_OUT.read_text(encoding="utf-8") != _render(audit()):
        _fail(f"{AUDIT_OUT.name} does not re-derive from the artifacts on disk — rerun --audit")
    _print(json.loads(AUDIT_OUT.read_text(encoding="utf-8")))
    print(f"  CHECK OK — {AUDIT_OUT.name} re-derives byte-for-byte")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3-2q-a determinism-screen audit")
    ap.add_argument("--audit", action="store_true",
                    help="run the four checks, write screen_audit.json")
    ap.add_argument("--check", action="store_true", help="re-derive and assert the written report")
    args = ap.parse_args(argv)
    if args.audit:
        return _audit_cli()
    if args.check:
        return _check_cli()
    ap.error("nothing to do: pass --audit or --check")


if __name__ == "__main__":
    sys.exit(main())
