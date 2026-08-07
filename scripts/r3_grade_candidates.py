#!/usr/bin/env python3
"""R3-3a — grade the committed candidate set through the FROZEN R0 verifier path.

Candidate verdicts are an INPUT to R3-3 pair building. They are NOT an R3 number, and nothing
here compares a candidate to the referent.

WHICH FROZEN MODULE. The unit brief said "the frozen r3_verdict module". Search resolves that name
to sft/eval/r3_verdict.py, which is the AGGREGATE P1-P4 stop rule (two grade artifacts in, PASS or
CLOSE out) — it cannot grade a row, and running it would need the baseline artifact this unit
forbids touching. The row-level frozen path is eval.harness.grade_problem over
rtlforge.verifier.core.evaluate, reached through the SAME primitives build_pairs.verify_signals
uses. Both readings are pinned in docs/specs/r3_grade_contract.json; r3_verdict.py stays UNRUN and
is pinned there so that claim is checkable.

NO FROZEN MODULE IS EDITED (D60 no-repair). The candidate rows carry build_pairs' field names
(prompt_id / candidate_idx); the verdict rows carry this contract's names (problem_id / sample_idx).
That mapping — the whole adapter — lives here.

Needs iverilog, vvp AND yosys, so the decisive run is inside the R0 image:

  docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 \\
      python scripts/r3_grade_candidates.py --strict                      # segment 1
  docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 \\
      python scripts/r3_grade_candidates.py --strict --segment pool_growth_01

R3-3j — `--segment` names the input preds, the two output paths AND the pinned id list, all through
r3_cand_merge's ONE map (see resolve()). Unset MEANS segment 1 and is byte-for-byte what R3-3a ran.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_merge as MG  # noqa: E402 — the SEGMENT map, the merged input names, the one id reader

CONTRACT = ROOT / "docs/specs/r3_grade_contract.json"
VERDICT_EXIT = {"PASS": 0, "FAIL": 1, "ERROR": 2, "TIMEOUT": 124}


def _sha_bin(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_text(path) -> str:
    """Universal-newline decoded — the rule scripts/r3_cand_protocol.py uses, so a CRLF checkout
    of a .py cannot false-fire the pin."""
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _rel(path: Path) -> str:
    """Repo-relative posix path. A path OUTSIDE the repo keeps its absolute form rather than
    raising — it is simply not an admissible input, and refusal belongs to assert_pins."""
    p = Path(path).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()


def _sha_of(entry: dict, path: Path) -> str:
    return _sha_bin(path) if entry["hash"] == "binary_sha256" else _sha_text(path)


def _tool_version(exe: str) -> str:
    try:
        p = subprocess.run([exe, "-V"], capture_output=True, text=True, timeout=30)
        return ((p.stdout or p.stderr).strip().splitlines() or ["<no output>"])[0]
    except Exception as e:                       # absent tool is provenance, not a crash
        return f"<unavailable: {type(e).__name__}>"


# --- segment resolution ------------------------------------------------------

def resolve(segment: str | None, preds=None, out_dir=None) -> tuple[Path, Path, Path, list[str]]:
    """R3-3j — SEGMENT AWARENESS, in the same shape R3-3h gave the ingest and in no other: ONE word
    resolves the input preds, the two output paths AND the pinned id list, through r3_cand_merge's
    map and r3_shard_plan's one reader — so the rows and the ids can never name different segments.
    `segment=None` MEANS segment 1 (the map's own key) and reproduces R3-3a's three literals exactly.

    --preds / --out-dir still override, because the fixture tests and the two-pass byte-identity
    rehearsal need them; the FILE NAMES always come from the map, never from a call site."""
    ids = MG.segment_ids(segment)                       # refuses an unknown segment name
    paths = MG.CandShardPaths(ROOT, segment=segment)
    graded = paths.graded
    p = Path(preds).resolve() if preds else paths.merged["preds"]
    d = Path(out_dir).resolve() if out_dir else graded["verdicts"].parent
    vpath, rpath = d / graded["verdicts"].name, d / graded["receipt"].name
    if segment is not None:
        seg1 = MG.CandShardPaths(ROOT).graded["verdicts"]
        if vpath == seg1 or vpath.parent == seg1.parent:
            raise SystemExit(
                f"R3 GRADE REFUSED [segment] — segment {segment!r} resolved its verdicts to "
                f"{_rel(vpath)}, inside segment 1's grading namespace. Segment 1 (segment=None) "
                f"owns {_rel(seg1)}, the frozen 656-row artifact that pairs.jsonl and every "
                f"recorded sha256 describe; segment {segment!r} owns {_rel(graded['verdicts'])}. "
                "Drop --out-dir and the segment names its own.")
    return p, vpath, rpath, ids


# --- pins --------------------------------------------------------------------

def assert_pins(contract: dict, preds: Path, *, strict: bool, segment: str | None = None) -> dict:
    """Every pin in the contract, checked BEFORE any work. Returns the observed shas.

    R3-3j — the contract's admissible list is segment 1's (it was frozen at R3-3a, before a second
    segment existed). A NAMED segment is admissible at exactly ONE path, and that path is read off
    the writer (CandShardPaths.merged) rather than added to the frozen contract or spelled here."""
    problems, observed = [], {"inputs": {}, "frozen_modules": {}}

    rel = _rel(preds)
    admissible = (contract["inputs"]["admissible_preds_paths"] if segment is None else
                  [_rel(MG.CandShardPaths(ROOT, segment=segment).merged["preds"])])
    if rel not in admissible:
        problems.append(f"--preds {rel} is not an admissible input; "
                        f"{'the contract declares' if segment is None else f'segment {segment!r} is'}"
                        f" {admissible}")

    for name in ("preds", "ingest_receipt", "fixture_preds"):
        e = contract["inputs"][name]
        p = ROOT / e["path"]
        if not p.exists():
            problems.append(f"input {name} missing: {e['path']}")
            continue
        got = _sha_of(e, p)
        observed["inputs"][e["path"]] = got
        if got != e["sha256"]:
            problems.append(f"input {name} ({e['path']}) sha256 {got[:12]}.. != pinned "
                            f"{e['sha256'][:12]}..")

    if segment is not None and Path(preds).exists():
        # the segment's OWN input, observed not pinned — no pin for it exists in a contract frozen
        # one segment earlier, and the receipt must still record the bytes it actually graded.
        observed["inputs"][rel] = _sha_bin(preds)

    for name, e in contract["the_frozen_module_this_unit_runs"].items():
        if not isinstance(e, dict) or "path" not in e:
            continue                              # the explanatory `note` string
        p = ROOT / e["path"]
        if not p.exists():
            problems.append(f"frozen module {name} missing: {e['path']}")
            continue
        got = _sha_of(e, p)
        observed["frozen_modules"][e["path"]] = got
        if got != e["sha256"]:
            problems.append(f"frozen module {name} ({e['path']}) sha256 {got[:12]}.. != pinned "
                            f"{e['sha256'][:12]}..")

    if problems:
        msg = "CONTRACT PIN VIOLATION:\n  " + "\n  ".join(problems)
        if strict:
            raise SystemExit(msg)
        print(msg, file=sys.stderr)
    return observed


# --- grading -----------------------------------------------------------------

def _timeout_s() -> float:
    """The R0 verifier's OWN per-phase timeout — read, not restated (contract:hermeticity)."""
    from rtlforge.verifier import core as vcore
    return float(inspect.signature(vcore.evaluate).parameters["timeout_s"].default)


def grade_rows(rows: list[dict], timeout_s: float) -> tuple[list[dict], dict]:
    """Adapter + frozen grader, one row at a time. TIMEOUT and ERROR are RECORDED verdicts."""
    from bake.prompts import extract_rtl
    from eval.harness import SIGNAL_NAMES, grade_problem
    from sft.pref import build_pairs as BP
    from sft.pref import pool as poolmod

    pool_by_id = {p["task_id"]: p for p in poolmod.resolve_pool()}
    verdicts, timings = [], {}
    for r in rows:
        pid, idx = r["prompt_id"], r["candidate_idx"]          # adapter: names differ
        t0 = time.perf_counter()
        try:
            rtl, abstained = extract_rtl(r["completion"])
            tb = BP._resolve_testbench(pid, pool_by_id)
            g = grade_problem({"id": pid, "testbench": tb}, rtl or "",
                              abstained=abstained, timeout_s=timeout_s)
            if g["timed_out"]:
                verdict = "TIMEOUT"
            elif g["functional_pass"]:
                verdict = "PASS"
            else:
                verdict = "FAIL"
            signals = {k: bool(g["signals"][k]) for k in SIGNAL_NAMES}
            err = None
        except Exception as e:                                  # never dropped, never a FAIL
            verdict, abstained, err = "ERROR", False, type(e).__name__
            signals = {k: False for k in SIGNAL_NAMES}
        timings[f"{pid}|{idx}"] = round((time.perf_counter() - t0) * 1000, 3)
        verdicts.append({
            "problem_id": pid,
            "sample_idx": idx,
            "shard_run_id": r["shard_run_id"],
            "verdict": verdict,
            "verifier_exit": VERDICT_EXIT[verdict],
            "completion_sha256": hashlib.sha256(r["completion"].encode("utf-8")).hexdigest(),
            "abstained": bool(abstained),
            "signals": signals,
            "error": err,
        })
    verdicts.sort(key=lambda v: (v["problem_id"], v["sample_idx"]))
    return verdicts, timings


def _render_verdicts(verdicts: list[dict]) -> bytes:
    return "".join(json.dumps(v, sort_keys=True) + "\n" for v in verdicts).encode("utf-8")


def _histogram(verdicts: list[dict]) -> dict:
    """Per-problem PASS-count histogram, buckets 0..8. A descriptive count over the candidate
    set — NOT an accuracy, NOT comparable to any base number (contract:non_goals)."""
    per_problem: dict = {}
    for v in verdicts:
        per_problem.setdefault(v["problem_id"], 0)
        per_problem[v["problem_id"]] += 1 if v["verdict"] == "PASS" else 0
    hist = {str(b): 0 for b in range(9)}
    for n in per_problem.values():
        hist[str(n)] = hist.get(str(n), 0) + 1
    return hist


# --- driver ------------------------------------------------------------------

def run(preds=None, out_dir=None, *, strict: bool, segment: str | None = None) -> int:
    preds, vpath, rpath, ids = resolve(segment, preds, out_dir)
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    observed = assert_pins(contract, preds, strict=strict, segment=segment)

    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    rows = [json.loads(ln) for ln in preds.read_text(encoding="utf-8").splitlines() if ln.strip()]
    timeout_s = _timeout_s()
    verdicts, timings = grade_rows(rows, timeout_s)
    wall_ms_total = round((time.perf_counter() - t0) * 1000, 3)

    seen = {(v["problem_id"], v["sample_idx"]) for v in verdicts}
    if len(seen) != len(verdicts) and strict:
        raise SystemExit("duplicate (problem_id, sample_idx) in the graded rows")

    if segment is not None:
        got = {v["problem_id"] for v in verdicts}
        if got != set(ids):
            raise SystemExit(
                f"SEGMENT ID MISMATCH — segment {segment!r} pins {len(ids)} problems but the graded "
                f"rows cover {len(got)}: missing {sorted(set(ids) - got)[:5]}, "
                f"unpinned {sorted(got - set(ids))[:5]}. The rows and the pinned id list must name "
                "the same segment; no verdict artifact is written.")

    blob = _render_verdicts(verdicts)
    counts = {k: sum(1 for v in verdicts if v["verdict"] == k) for k in
              ("PASS", "FAIL", "TIMEOUT", "ERROR")}
    receipt = {
        "unit": "R3-3a",
        "contract": {"path": "docs/specs/r3_grade_contract.json",
                     "sha256": _sha_bin(CONTRACT)},
        "script": {"path": "scripts/r3_grade_candidates.py",
                   "sha256": _sha_text(Path(__file__))},
        "inputs": observed["inputs"],
        "preds_used": _rel(preds),
        "frozen_modules": observed["frozen_modules"],
        "adapter_required": contract["adapter"]["required"],
        "adapter": contract["adapter"],
        "n_rows": len(verdicts),
        "n_problems": len({v["problem_id"] for v in verdicts}),
        "counts": counts,
        "per_problem_pass_histogram": _histogram(verdicts),
        "abstained_rows": sum(1 for v in verdicts if v["abstained"]),
        "verifier_tool_versions": {t: _tool_version(t) for t in ("iverilog", "vvp", "yosys")},
        "timeout_s": timeout_s,
        "timeout_provenance": contract["hermeticity"]["timeout_provenance"],
        "network": "none",
        "gpu": "none",
        "verdicts_sha256": hashlib.sha256(blob).hexdigest(),
        "claim": "CANDIDATE VERDICTS ONLY — NOT AN R3 NUMBER, NOT COMPARED TO THE REFERENT",
        "volatile": {
            "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "wall_ms_total": wall_ms_total,
            "per_row_wall_ms": timings,
        },
    }

    if segment is not None:                    # segment 1's receipt keeps its R3-3a key set exactly
        receipt["segment"] = segment

    vpath.parent.mkdir(parents=True, exist_ok=True)

    if vpath.exists() and rpath.exists():
        if vpath.read_bytes() == blob:
            print(f"NO-OP — {vpath.name} already byte-identical over the pinned input "
                  f"({len(verdicts)} rows); nothing rewritten.")
            return 0
        msg = ("IDEMPOTENCY VIOLATION: the existing verdicts.jsonl differs from a fresh grading "
               "of the same byte-pinned input. That is a contradiction, not an update.")
        if strict:
            raise SystemExit(msg)
        print(msg, file=sys.stderr)

    # atomic: temp + replace, so a failure above leaves NO partial artifact
    vtmp, rtmp = vpath.with_suffix(".jsonl.tmp"), rpath.with_suffix(".json.tmp")
    vtmp.write_bytes(blob)
    rtmp.write_bytes((json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    os.replace(vtmp, vpath)
    os.replace(rtmp, rpath)

    print(f"rows={len(verdicts)} problems={receipt['n_problems']} counts={counts} "
          f"abstained={receipt['abstained_rows']} timeout_s={timeout_s} "
          f"verdicts_sha256={receipt['verdicts_sha256'][:12]}.. wall_ms={wall_ms_total:.0f}")
    print(receipt["claim"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Grade R3 candidates through the frozen R0 verifier")
    ap.add_argument("--preds", default=None, help="override the segment's merged preds")
    ap.add_argument("--out-dir", default=None, help="override the DIRECTORY; the file names always "
                                                    "come from the segment map")
    ap.add_argument("--segment", default=None,
                    help="grade the segment namespaced under " + MG.SEGMENT_DIR + " (e.g. "
                         "pool_growth_01); omit for segment 1's original names")
    ap.add_argument("--strict", action="store_true",
                    help="every contract check is a HARD FAIL (non-zero exit, no partial artifact)")
    args = ap.parse_args(argv)
    return run(args.preds, args.out_dir, strict=args.strict, segment=args.segment)


if __name__ == "__main__":
    raise SystemExit(main())
