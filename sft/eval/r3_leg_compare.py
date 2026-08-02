"""R3-2m — split the base public drop into QUANTIZATION vs LIBRARY DRIFT (baseline only).

Leg A = base @ 4-bit NF4 (device_map={'':0}); Leg B = base @ fp16 unquantized (device_map=auto).
Both decode byte-identical to R1c (greedy, 1024). Leg A public = 46/155 = 0.297 (the amended D39
referent, read-only from grade_base_4bit.json). Leg B is the fp16 re-measurement. R1c float16
public = 59/155 = 0.381. If fp16 reproduces R1c, the 4-bit drop is QUANTIZATION; if fp16 also
drops, the stack DRIFTED and 0.381 is no longer reproducible.

This module is DEPENDENCY-FREE (stdlib only: math.comb, statistics.NormalDist) so it runs inside
the verifier image, which carries no scipy/numpy. It NEVER grades — grading is grade_r2f in docker;
here we only verify ingest integrity and derive the pre-committed verdict from graded artifacts.

    python sft/eval/r3_leg_compare.py            # verify_ingest + write leg_compare.json
    python sft/eval/r3_leg_compare.py --check    # re-derive verdict + integrity, no writes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parent.parent.parent
PREDS = ROOT / "sft/data/r3_baseline_preds.jsonl"
PROVENANCE = ROOT / "sft/data/r3_baseline_preds.provenance.json"
META = ROOT / "sft/data/r3_baseline_meta.json"
GRADE_A = ROOT / "sft/runs/r3_baseline/grade_base_4bit.json"      # referent, read-only
GRADE_B = ROOT / "sft/runs/r3_baseline/grade_base_fp16.json"      # leg B (this unit)
REGRADE_A = ROOT / "sft/runs/r3_baseline/_regrade_A_check.json"   # control, never a referent
GRADE_R1C = ROOT / "sft/runs/r2f_7b/r1_baseline_grade.json"       # R1c per-task (fp16, 59/155)
LEG_COMPARE = ROOT / "sft/runs/r3_baseline/leg_compare.json"

N_A, N_B = 197, 155
R1C_PUBLIC = (59, 155)                        # 0.381 — the float16 referent under test
R1C_RATE = R1C_PUBLIC[0] / R1C_PUBLIC[1]
CONTROL = {"public": (46, 155), "held": (6, 12), "probe": (8, 30)}  # leg-A regrade must reproduce


# ---------------------------------------------------------------- pure stats
def wilson_ci(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Pure stdlib."""
    if n == 0:
        return (0.0, 1.0)
    z = NormalDist().inv_cdf(1 - (1 - conf) / 2)
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    return (center - half, center + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p on discordant pairs (b, c). No continuity correction."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def classify(p: float, a_rate: float, b_rate: float, wilson_b: tuple[float, float]) -> str:
    """PRE-COMMITTED verdict — written before any Leg B number is read. DIAGNOSTIC only; the
    pre-registered P1/P2/P3/P4 thresholds are untouched by this."""
    lo, hi = wilson_b
    contains_r1c = lo <= R1C_RATE <= hi
    if p < 0.05 and b_rate > a_rate and contains_r1c:
        return "QUANT_EXPLAINS_DROP"
    if p >= 0.05 and not contains_r1c:
        return "STACK_DRIFT"
    return "MIXED_UNRESOLVED"


CONSEQUENCE = {
    "QUANT_EXPLAINS_DROP":
        "base@4bit 0.297 is the FINAL locked referent; D39 amendment certified; R1c reproduces "
        "under fp16; OPEN BLOCKER closed.",
    "STACK_DRIFT":
        "R1c float16 0.381 is NOT reproducible on the current stack; it is retired as a referent "
        "(retained in RESULTS as historical); base@4bit remains the sole referent; ALL pre-R3 "
        "float16 numbers (incl. R2f) are non-comparable to R3, so the R2f within-dtype re-eval "
        "becomes mandatory before any R2f claim.",
    "MIXED_UNRESOLVED":
        "OPEN BLOCKER stays open; no candidate generation; next diagnostic = 30-row probe under "
        "R1c's exact pinned library versions vs the current Kaggle image.",
}


# ---------------------------------------------------------------- helpers
def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip()]


def _canon(lines: list[str]) -> str:
    return "".join(ln + "\n" for ln in lines)


def _fail(msg: str):
    raise SystemExit(f"INGEST FAIL — {msg}")


# ---------------------------------------------------------------- A. verify ingest
def verify_ingest(preds_path=PREDS, provenance_path=PROVENANCE, meta_path=META) -> dict:
    """Assert the staged 352-row file against the recorded provenance. Hard-fail, never repair."""
    prov = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
    text = Path(preds_path).read_text(encoding="utf-8")
    lines = _lines(text)
    rows = [json.loads(ln) for ln in lines]

    # 1. counts + leg partition
    if len(rows) != N_A + N_B:
        _fail(f"expected {N_A + N_B} rows, got {len(rows)}")
    a_rows = [r for r in rows if r.get("leg", "").startswith("A")]
    b_rows = [r for r in rows if r.get("leg", "").startswith("B")]
    if len(a_rows) != N_A or len(b_rows) != N_B:
        _fail(f"leg partition wrong: A={len(a_rows)} B={len(b_rows)} (want {N_A}/{N_B})")
    # 1a. positional byte-identity: first 197 lines == HEAD blob (git-free, via provenance sha)
    if _sha(_canon(lines[:N_A])) != prov["head_blob_sha256"]:
        _fail("first 197 lines are NOT byte-identical to the HEAD leg-A blob (provenance sha mismatch)")
    if rows[:N_A] != a_rows:
        _fail("leg-A rows are not the first 197 lines (staging order violated)")
    # 1b. order-independent by task_id
    if len({r["id"] for r in a_rows}) != N_A or len({r["id"] for r in b_rows}) != N_B:
        _fail("task_ids not unique within a leg")

    # 2. leg-B DERIVED load_config (R3-2l)
    a_rev = a_rows[0]["load_config"]["revision"]
    for r in b_rows:
        lc = r["load_config"]
        if lc.get("load_in_4bit") is not False:
            _fail(f"leg-B load_in_4bit must be False, got {lc.get('load_in_4bit')} (id={r['id']})")
        if lc.get("quant_type") is not None:
            _fail(f"leg-B quant config must be None/absent, got {lc.get('quant_type')} (id={r['id']})")
        if lc.get("dtype") != "float16":
            _fail(f"leg-B torch_dtype must be float16, got {lc.get('dtype')} (id={r['id']})")
        if lc.get("device_map") != "auto":
            _fail(f"leg-B device_map must be 'auto', got {lc.get('device_map')} (id={r['id']})")
        if lc.get("revision") != a_rev:
            _fail(f"leg-B revision {lc.get('revision')} != leg-A pinned revision {a_rev} (id={r['id']})")

    # 3. decode parity — rows carry no decode fields here; the authoritative source is the meta
    #    file's eval_decode (independently re-enforced by grade_r2f.assert_decode_parity at grade
    #    time). If a row DOES carry decode, assert it too.
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    dec = meta.get("eval_decode", {})
    decode_source = "meta.eval_decode"
    if dec.get("do_sample") is not False or dec.get("gen_max_new_tokens") != 1024:
        _fail(f"decode parity: meta eval_decode must be do_sample=False, gen_max_new_tokens=1024; got {dec}")
    for r in b_rows:
        if "do_sample" in r or "max_new_tokens" in r:
            decode_source = "row+meta"
            if r.get("do_sample") is not False or r.get("max_new_tokens") != 1024:
                _fail(f"decode parity: row {r['id']} records non-parity decode {r.get('do_sample')}/{r.get('max_new_tokens')}")

    # 4. prompt parity
    has_prompt = any(("prompt" in r or "prompt_sha256" in r) for r in rows)
    if has_prompt:
        by = {}
        for r in rows:
            key = r.get("prompt_sha256") or _sha(r.get("prompt", ""))
            by.setdefault(r["id"], set()).add(key)
        bad = {tid: v for tid, v in by.items() if len(v) > 1}
        if bad:
            _fail(f"prompt parity: differing prompts per task_id for {sorted(bad)[:5]}")
        prompt_parity = "verified"
    else:
        prompt_parity = "unavailable"

    return {
        "rows": len(rows), "leg_a": len(a_rows), "leg_b": len(b_rows),
        "head_blob_sha256": prov["head_blob_sha256"], "staged_sha256": _sha(text),
        "leg_b_revision": a_rev, "decode_source": decode_source, "prompt_parity": prompt_parity,
    }


# ---------------------------------------------------------------- B/C. verdict from artifacts
def _public_pass(grade_path) -> dict[str, bool]:
    g = json.loads(Path(grade_path).read_text(encoding="utf-8"))
    return {p["id"]: bool(p["functional_pass"]) for p in g["splits"]["public"]["problems"]}


def _split_counts(grade_path) -> dict:
    g = json.loads(Path(grade_path).read_text(encoding="utf-8"))
    return {s: {"pass": blk["summary"]["functional_pass"], "n": blk["summary"]["n"]}
            for s, blk in g["splits"].items()}


def _cells(x: dict[str, bool], y: dict[str, bool], ids: list[str]) -> dict:
    """2x2 for paired x (reference) vs y on shared ids: n11 both pass, n10 x&!y, n01 !x&y, n00 both fail."""
    n11 = sum(1 for i in ids if x[i] and y[i])
    n10 = sum(1 for i in ids if x[i] and not y[i])
    n01 = sum(1 for i in ids if not x[i] and y[i])
    n00 = sum(1 for i in ids if not x[i] and not y[i])
    return {"n11": n11, "n10": n10, "n01": n01, "n00": n00}


def build_leg_compare(grade_a=GRADE_A, grade_b=GRADE_B, grade_r1c=GRADE_R1C) -> dict:
    A = _public_pass(grade_a)
    B = _public_pass(grade_b)
    ids = sorted(A)
    if set(A) != set(B):
        _fail(f"leg A/B public id sets differ ({len(set(A) ^ set(B))} symmetric-diff ids)")
    kA, kB = sum(A.values()), sum(B.values())
    a_rate, b_rate = kA / N_B, kB / N_B

    # B vs A (quant contrast): discordant cells drive McNemar
    ba = _cells(A, B, ids)                 # reference = A
    p_ba = mcnemar_exact(ba["n10"], ba["n01"])
    wb = wilson_ci(kB, N_B)
    wa = wilson_ci(kA, N_B)
    verdict = classify(p_ba, a_rate, b_rate, wb)

    out = {
        "unit": "R3-2m",
        "inputs": {
            "grade_a": str(Path(grade_a).relative_to(ROOT)).replace("\\", "/"),
            "grade_b": str(Path(grade_b).relative_to(ROOT)).replace("\\", "/"),
            "grade_a_sha256": _sha(Path(grade_a).read_text(encoding="utf-8")),
            "grade_b_sha256": _sha(Path(grade_b).read_text(encoding="utf-8")),
        },
        "leg_a_public": {"pass": kA, "n": N_B, "rate": a_rate, "wilson95": list(wa)},
        "leg_b_public": {"pass": kB, "n": N_B, "rate": b_rate, "wilson95": list(wb)},
        "b_vs_a": {"cells": ba, "mcnemar_p": p_ba,
                   "note": "DIAGNOSTIC only — pre-registered P1/P2/P3/P4 thresholds untouched"},
        "r1c_reference": {"pass": R1C_PUBLIC[0], "n": R1C_PUBLIC[1], "rate": R1C_RATE},
        "split_counts": {"leg_a": _split_counts(grade_a), "leg_b": _split_counts(grade_b)},
        "verdict": verdict,
        "consequence": CONSEQUENCE[verdict],
    }

    # optional B vs R1c (paired if the per-task R1c file covers the same 155 public ids)
    if Path(grade_r1c).exists():
        R = _public_pass(grade_r1c)
        if set(R) == set(A):
            bc = _cells(R, B, ids)         # reference = R1c
            out["r1c_paired"] = {
                "cells": bc, "mcnemar_p": mcnemar_exact(bc["n10"], bc["n01"]),
                "r1c_pass": sum(R.values()), "n": N_B,
                "note": "B vs R1c fp16 (same 155 public tasks): concordant => stack reproduces R1c",
            }
        else:
            out["r1c_paired"] = "unavailable"
    else:
        out["r1c_paired"] = "unavailable"
    # unpaired Wilson comparison to 0.381 is always emitted
    out["r1c_unpaired"] = {"wilson95_b_contains_0.381": wb[0] <= R1C_RATE <= wb[1],
                           "wilson95_b": list(wb), "r1c_rate": R1C_RATE}
    return out


def check_control(regrade_path=REGRADE_A) -> dict:
    """The leg-A regrade is now the proof the reconstruction was lossless."""
    got = _split_counts(regrade_path)
    for split, (pk, pn) in CONTROL.items():
        g = got.get(split)
        if g is None or (g["pass"], g["n"]) != (pk, pn):
            _fail(f"CONTROL DRIFT — _regrade_A_check {split} = {g}, expected pass={pk}/{pn}. "
                  "Staging corrupted leg A OR grader drifted; emit no verdict.")
    return got


# ---------------------------------------------------------------- CLI
def _run(check: bool) -> int:
    ingest = verify_ingest()
    if check:
        control = check_control()
        recomputed = build_leg_compare()
        if not LEG_COMPARE.exists():
            _fail(f"{LEG_COMPARE.name} missing; run without --check first")
        on_disk = json.loads(LEG_COMPARE.read_text(encoding="utf-8"))
        for key in ("verdict", "b_vs_a", "leg_b_public"):
            if on_disk.get(key) != recomputed.get(key):
                _fail(f"leg_compare.json {key} does not match re-derivation (artifact drift)")
        # referent intactness proxy (git-free): grade_base_4bit public still 46/155
        if _split_counts(GRADE_A)["public"] != {"pass": 46, "n": 155}:
            _fail("grade_base_4bit public != 46/155 — referent changed")
        print(f"CHECK OK — ingest {ingest['rows']} rows | control {control} | "
              f"verdict={on_disk['verdict']}")
        return 0
    if REGRADE_A.exists():
        check_control()
    lc = build_leg_compare()
    LEG_COMPARE.parent.mkdir(parents=True, exist_ok=True)
    LEG_COMPARE.write_text(json.dumps(lc, indent=2) + "\n", encoding="utf-8")
    print(f"leg_compare.json written | leg A {lc['leg_a_public']['pass']}/155  "
          f"leg B {lc['leg_b_public']['pass']}/155  McNemar(B,A) p={lc['b_vs_a']['mcnemar_p']:.4g}  "
          f"VERDICT={lc['verdict']}")
    print(f"  -> {lc['consequence']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3-2m leg compare: quant vs stack drift")
    ap.add_argument("--check", action="store_true",
                    help="re-derive verdict + integrity asserts from existing artifacts (no writes)")
    args = ap.parse_args(argv)
    return _run(args.check)


if __name__ == "__main__":
    sys.exit(main())
