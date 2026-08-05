#!/usr/bin/env python3
"""R3-2u — ingest the copied-back R3 ARM artifacts against the FROZEN contract. READ-ONLY.

Consumes docs/specs/r3_arm_artifact_spec_v1.md (pre-registered at 4ce8163) and scripts/r3_p1p4.py
(frozen at f2bbb10). It DEFINES NOTHING: every row-level rule is the frozen evaluator's, reached by
calling it, because a second implementation of the contract is a second contract.

WHAT THIS ADDS over r3_p1p4.ingest_arm, and only this — the OUT-OF-FILE evidence, which is the
whole basis of the independence claim (contract section 8). The rows themselves cannot carry it: a
`cp` of Leg A with stamps bolted on is byte-for-byte what a deterministic rerun produces.

  1. sha256 of all four copied-back artifacts
  2. run_id NON-COLLISION — differs from the screen's and from every run_id in the base preds
  3. the 11 MEASURED env keys + the run_id tie (contract section 3), via the same provenance_check
     the screen used; a key resolving to None/"" is INFERENCE, not measurement
  4. the mode banner, carrying path=arm and the SAME run_id the rows carry
  5. that session's pip freeze — CONTRACTUAL for the arm, not a courtesy (the R3-2p screen wrote one
     and never copied it back; see screen_skiplist.json statement 7)
  6. ANTI-COPY — the arm preds must not be byte-identical to any base preds file (hard fail)
  7. the row-level output identity rate vs base@4bit, REPORTED ONLY. Deliberately not a gate and
     compared to no threshold: under DETERMINISTIC_4BIT a high identity rate is the expected result
     of a deterministic path, not evidence of copying, and check 6 plus the run stamps already carry
     that question.

HARD-FAIL / NO-REPAIR (D60). --strict is the default and the only mode; there is no repair flag.
The receipt is the only write, and it is deterministic — running twice is byte-identical.

    python scripts/r3_arm_ingest.py --strict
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

import r3_p1p4 as E  # noqa: E402  — the FROZEN evaluator; every row rule comes from here
from sft.eval import r3_p1_protocol as P  # noqa: E402
from sft.eval import r3_screen_audit as A  # noqa: E402

# Contract section 1 — every path resolved from the spec, none invented here.
ARM_PREDS = ROOT / "sft/data/r3_arm_preds.jsonl"
ARM_ENV = ROOT / "sft/runs/r3_baseline/arm_env.json"
ARM_BANNER = ROOT / "sft/runs/r3_baseline/arm_banner.txt"
ARM_PIP_FREEZE = ROOT / "sft/runs/r3_baseline/arm_pip_freeze.txt"
ARM_GRADE = ROOT / "sft/runs/r3_baseline/grade_arm_4bit.json"
RECEIPT = ROOT / "sft/runs/r3_baseline/arm_ingest.json"

ARTIFACTS = {"arm_preds": ARM_PREDS, "arm_env": ARM_ENV,
             "arm_banner": ARM_BANNER, "arm_pip_freeze": ARM_PIP_FREEZE}

# Base preds the arm must not be a copy of.
BASE_PREDS_FILES = (P.BASELINE_PREDS, A.SCREEN_PREDS)

# A pip freeze of a real Kaggle session is hundreds of lines; a stub or a truncated copy is not.
MIN_PIP_FREEZE_LINES = 50

# STEP 2, resolved from the commit that WROTE grade_base_4bit.json (a082235, "graded hermetically
# --network none via sft.eval.grade_r2f"). Reused byte-for-byte with ONLY --preds and --out moved to
# the arm. No --leg: that flag arrived with the 352-row file (R3-2m) and selects A|B by prefix, so it
# would filter out every R3_ARM_4bit_nf4 row. Same image, same --network=none, same module.
GRADE_CMD = (
    "MSYS_NO_PATHCONV=1 docker run --rm --network=none -v \"$(pwd -W 2>/dev/null || pwd)\":/w -w /w "
    "rtlforge-verifier:r0 python -m sft.eval.grade_r2f "
    "--preds sft/data/r3_arm_preds.jsonl --out sft/runs/r3_baseline/grade_arm_4bit.json"
)


def _refuse(msg: str):
    """Contract section 4 — the ONLY outcome for a non-conforming artifact."""
    raise SystemExit(
        f"R3 ARM INGEST {E.SCHEMA_INSUFFICIENT} — {msg}\n"
        "REFUSING: no partial ingest, no repair, no re-stamp (D60). The only remedy is a RERUN "
        "under a conforming kernel.")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    """Repo-relative for display, absolute when the path is outside the repo (tmp_path fixtures)."""
    path = Path(path)
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def precheck() -> dict[str, str]:
    """All four artifacts present and non-empty, or nothing else runs."""
    absent = sorted(n for n, p in ARTIFACTS.items() if not p.exists() or p.stat().st_size == 0)
    if absent:
        for n in absent:
            p = ARTIFACTS[n]
            print(f"  {'MISSING' if not p.exists() else 'EMPTY  '} {n}: {_rel(p)}",
                  file=sys.stderr)
        print("ARM ARTIFACTS NOT PRESENT — run the Kaggle arm and copy back per "
              "sft/kaggle/R3_RUN.md 'THE ARM RUN'", file=sys.stderr)
        raise SystemExit(2)
    return {n: _sha256(p) for n, p in ARTIFACTS.items()}


def run_id_non_collision(run_id: str) -> dict:
    """One execution is one run_id, and it must be a NEW one. A rerun that reports the screen's id,
    or an id already present in the base preds, is not a second execution."""
    screen_env = json.loads(A.SCREEN_ENV.read_text(encoding="utf-8")) \
        if A.SCREEN_ENV.exists() else {}
    screen_run_id = screen_env.get("run_id")
    base_run_ids = sorted({r["run_id"] for r in P._read_jsonl(P.BASELINE_PREDS)
                           if r.get("run_id")})
    if screen_run_id and run_id == screen_run_id:
        _refuse(f"arm run_id {run_id!r} == the screen's run_id — this is the screen's output, "
                "not an independent arm run.")
    if run_id in base_run_ids:
        _refuse(f"arm run_id {run_id!r} already appears in {P.BASELINE_PREDS.name} — the rows come "
                "from a run that is already on record, not a new execution.")
    return {"arm": run_id, "screen": screen_run_id, "base_preds": base_run_ids,
            "collides": False}


def env_measured() -> dict:
    """Contract section 3 — the SAME 11 measured keys as screen_env.json, plus the run_id tie.

    provenance_check is the screen's own reader, reused rather than reimplemented; n=197 because the
    key NAME screen_n is kept (it holds the arm's row count) precisely so this rule does not fork."""
    rep = A.provenance_check(env_path=ARM_ENV, n=E.ARM_ROWS)
    if not rep.get("pass"):
        _refuse(f"arm_env.json is not a MEASURED provenance block: {rep.get('verdict')} "
                f"{rep.get('why') or rep.get('missing_keys')}")
    env = json.loads(ARM_ENV.read_text(encoding="utf-8"))
    declared = sorted(k for k in A.ENV_KEYS if env.get(k) in (None, ""))
    if declared:
        _refuse(f"env key(s) {declared} resolve to None/empty. Reconstructing a value from another "
                "run, the host or the lockfile is INFERENCE, not measurement (contract section 3).")
    keys = sorted(set(A.ENV_KEYS) | {"run_id"})
    return {"measured_keys": keys, "n_measured": len(keys),
            "provenance_verdict": rep.get("verdict"), "screen_n": env.get("screen_n")}


def banner_check(run_id: str) -> dict:
    """The mode banner, as the contract defines it (section 3): the `[mode]` line the kernel prints.

    NOTE the ARM_FLAG_LINE token `ARM = True` belongs to the STAGING log, not this file — R3_RUN.md
    puts it in build_and_push.sh's output ("[stage] ARM = True   # ARM_FLAG_LINE"), and the arm
    commit left the banner format deliberately UNCHANGED because `path=arm` already discriminates.
    Requiring it here would fail a conforming artifact on a rule the frozen contract never states."""
    text = ARM_BANNER.read_text(encoding="utf-8")
    for token in ("[mode]", "path=arm", f"run_id={run_id}"):
        if token not in text:
            _refuse(f"arm_banner.txt does not carry {token!r}. The banner is one of the three "
                    "out-of-file legs of the independence claim (contract section 8).")
    return {"sha256": _sha256(ARM_BANNER), "line": text.strip().splitlines()[0][:200],
            "run_id_matches_rows": True}


def pip_freeze_check() -> dict:
    """CONTRACTUAL for the arm. Its absence or emptiness is a FAIL, not a warning."""
    lines = [ln for ln in ARM_PIP_FREEZE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < MIN_PIP_FREEZE_LINES:
        _refuse(f"arm_pip_freeze.txt has {len(lines)} non-empty lines (< {MIN_PIP_FREEZE_LINES}) — "
                "that is not a real session's freeze, and it is the third leg of section 8.")
    return {"lines": len(lines), "sha256": _sha256(ARM_PIP_FREEZE)}


def anti_copy() -> dict:
    """HARD FAIL on byte-identity with any base preds file."""
    arm_bytes = ARM_PREDS.read_bytes()
    identical = sorted(p.name for p in BASE_PREDS_FILES
                       if p.exists() and p.read_bytes() == arm_bytes)
    if identical:
        _refuse(f"r3_arm_preds.jsonl is BYTE-IDENTICAL to {identical} — this is a copy, not a run.")
    return {"byte_identical_to": [], "compared_against": [p.name for p in BASE_PREDS_FILES]}


def identity_rate(rows: list[dict]) -> dict:
    """REPORTED ONLY — never gated, never compared to a threshold (see the module docstring)."""
    base = {r["id"]: r["completion"] for r in P._read_jsonl(P.BASELINE_PREDS)
            if r.get("leg") == P.LEG_A}
    shared = [r for r in rows if r["id"] in base]
    same = sum(1 for r in shared if r["completion"] == base[r["id"]])
    return {"identical": same, "n_compared": len(shared),
            "rate": round(same / len(shared), 6) if shared else None,
            "gated": False,
            "note": "reported metric only; DETERMINISTIC_4BIT makes a high rate the expected "
                    "result of a deterministic path, not evidence of copying"}


def ingest() -> dict:
    shas = precheck()
    rows = P._read_jsonl(ARM_PREDS)

    # Every row-level contract rule, from the FROZEN evaluator. Not reimplemented here.
    ingested = E.ingest_arm(ARM_PREDS)

    # D65 — parity read from the PREDS rows on BOTH sides, through the same primitive r3_verdict
    # would use. grade_base_4bit.json records no load_config and its sha is pinned; it cannot answer.
    from sft.eval.grade_r2f import assert_load_parity
    parity = assert_load_parity(ingested["leg_a_load_config"], ingested["load_config"],
                                a_name="base@4bit_leg_a_preds", b_name="r3_arm_preds")

    return {
        "unit": "R3-2u",
        "contract": "docs/specs/r3_arm_artifact_spec_v1.md@4ce8163",
        "evaluator": "scripts/r3_p1p4.py@f2bbb10",
        "frozen_drift": P.frozen_drift(),
        "sha256": shas,
        "run_id": ingested["run_id"],
        "run_id_non_collision": run_id_non_collision(ingested["run_id"]),
        "rows": ingested["n"],
        "split_counts": ingested["split_counts"],
        "same_id_set_as_leg_a": ingested["same_set"],
        "same_emission_order_as_leg_a": ingested["same_order"],
        "leg": ingested["leg"],
        "load_config_parity": {"verdict": parity,
                               "arm": ingested["load_config"],
                               "base_4bit_leg_a": ingested["leg_a_load_config"]},
        "env": env_measured(),
        "banner": banner_check(ingested["run_id"]),
        "pip_freeze": pip_freeze_check(),
        "anti_copy": anti_copy(),
        "identity_vs_base_4bit": identity_rate(rows),
        "grade_cmd": GRADE_CMD,
        "grade_cmd_sha256": hashlib.sha256(GRADE_CMD.encode("utf-8")).hexdigest(),
        "grade_out": _rel(ARM_GRADE),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3 arm artifact ingest (strict, no repair)")
    ap.add_argument("--strict", action="store_true", default=True,
                    help="the default and only mode; accepted so the DoD command reads explicitly")
    ap.add_argument("--out", default=str(RECEIPT))
    args = ap.parse_args(argv)

    rec = ingest()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8", newline="\n")

    idr = rec["identity_vs_base_4bit"]
    print(f"ARM INGEST OK — {rec['rows']} rows {rec['split_counts']}, run_id {rec['run_id']}")
    print(f"  parity   : {rec['load_config_parity']['verdict']} (read from preds rows, D65)")
    print(f"  evidence : env {rec['env']['n_measured']} measured keys | banner "
          f"{rec['banner']['sha256'][:12]}.. | pip freeze {rec['pip_freeze']['lines']} lines")
    print(f"  identity : {idr['identical']}/{idr['n_compared']} = {idr['rate']} "
          f"(REPORTED ONLY, not a gate)")
    print(f"  grade    : {rec['grade_cmd_sha256'][:12]}.. -> {rec['grade_out']}")
    print(f"  wrote {_rel(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
