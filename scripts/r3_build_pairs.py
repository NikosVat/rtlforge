#!/usr/bin/env python3
"""R3-3c — build the R3-3 preference pairs under the PRE-REGISTERED pairing ruling.

The ruling is docs/specs/r3_pair_yield_amendment_01.json, pinned as the 9th entry of the candidate
byte-freeze registry BEFORE this script produced a byte. It says D33 governs: strictly-different
composite over the lexicographic ladder (rung > synthesizes > no-latch), ties dropped, <=4 pairs
per prompt, adjacent-rung pairs RETAINED. sft/pref/build_pairs.py has implemented exactly that
since R3-1 and is consumed UNMODIFIED here. The competing binary rule (chosen=any passing
candidate, rejected=any failing one) is REJECTED by the amendment and is implemented NOWHERE.

So this file is an ADAPTER, not a rule. It does three things and takes no pairing decision:

  1. PINS. verdicts.jsonl, r3_cand_preds.jsonl (binary sha, their eol is pinned in .gitattributes),
     build_pairs.py and the amendment (text sha, the rule scripts/r3_cand_protocol.py uses).
     Nothing is read until all four match.
  2. PROJECTS. The graded rows carry the grading contract's names (problem_id / sample_idx) and no
     completion; the candidate rows carry build_pairs' names (prompt_id / candidate_idx) and the
     completion. Join on that mapping, verified row-by-row against the recorded completion_sha256,
     and hand build_pairs the schema it already expects. Rename/select only.
  3. RE-PROJECTS. build_pairs' pair rows become the committed artifact, plus a receipt carrying
     every REPORT-ONLY diagnostic the amendment names, plus the yield result with the gate applied
     on its TWO criteria — YIELD_MIN_PAIRS and YIELD_MIN_PROBLEMS — and nothing else.

Byte-idempotent by construction: no timestamps, no wall clock, no run ids of its own. Re-running it
on the pinned inputs rewrites nothing.

    python scripts/r3_build_pairs.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_merge as MG  # noqa: E402 — the ONE segment map; no path is re-spelled here
from sft.pref import build_pairs as BP   # noqa: E402  the LOCKED D33 rule, imported not reimplemented
from sft.pref import pool as poolmod     # noqa: E402

CONTRACT = ROOT / "docs/specs/r3_pair_yield_contract.json"
AMENDMENT = ROOT / "docs/specs/r3_pair_yield_amendment_01.json"

# The three FROZEN output names. R3-3k: segment 1 alone must keep resolving to exactly these, so
# they are file NAMES joined onto a directory the map yields — never a re-spelled sft/runs literal.
PAIRS_NAME = "pairs.jsonl"
RECEIPT_NAME = "pair_build_receipt.json"
YIELD_NAME = "r3_pair_yield_result.json"
UNION_PREFIX = "union_"

VERDICTS_SHA256 = "48fac24096a9ada48b4aa98dc2639b04b53687ce57ff5794c6b0f31804ca65d7"
PREDS_SHA256 = "e377dad5dece76b956baa6dbba6b1a7cce78803e8951eb4f96a555e19fb7ae78"
BUILD_PAIRS_SHA256 = "f9b535bc3ffe106f4987b9d79d9ba358a74231541b847c94758394c686bce58d"
AMENDMENT_SHA256 = "9b3240f6cc01375688bf69de4aa6df908193385e9cc491480ca54be097ae6d45"

# Per-segment input pins. Segment 1's two artifacts are pinned BY BYTES (R3-3c). Segment 2 has no
# pin and gets none here: no registry frozen one segment earlier can carry one, and inventing one
# now would be this unit pinning its own input. Its bytes are OBSERVED into the receipt instead —
# the D98 precedent, where segment-2 admissibility was resolved in the DRIVER, not by amending a
# frozen contract.
SEGMENT_PINS: dict[str | None, dict[str, str]] = {
    None: {"verdicts": VERDICTS_SHA256, "preds": PREDS_SHA256},
}

# The keys build_pairs reads off a candidate row. `signals` is added from the verdicts.
PROJECTED_KEYS = ("prompt_id", "candidate_idx", "seed", "completion", "source", "family")


# --- segment resolution (the ONE map, never a literal) ------------------------

def segment_key(name):
    """A CLI token -> the map's own key. Segment 1's key IS the sentinel `None`; `--segment None`
    spells that sentinel with the map's own repr rather than introducing a second alias for it."""
    return None if name == "None" else name


def inputs_for(segment):
    """(verdicts, preds) for a NAMED segment, both off r3_cand_merge's map: the `graded` slot R3-3j
    added and the `merged` slot the writer already owned. An unknown segment REFUSES in
    MG.segment_ids rather than falling back to segment 1."""
    MG.segment_ids(segment)                                   # refuses an unknown name
    p = MG.CandShardPaths(ROOT, segment=segment)
    return p.graded["verdicts"], p.merged["preds"]


def pairs_for(segments, out_root=None) -> dict:
    """The output triple for a SET of segments — the one derivation, on the same map.

      * exactly [None] (segment 1)  -> the FROZEN names, so R3-3c stays exactly reproducible.
      * len > 1                     -> a `union_` stem suffix over the SORTED segment names, so
                                       argument ORDER cannot change the output name.

    The directory comes from the map (segment 1's grading dir is the pair dir); `out_root` moves the
    whole tree so a determinism pass can write OUTSIDE the repo. Promotion is a copy after
    agreement, never a write-in-place during a trial pass."""
    segs = sorted(dict.fromkeys(segments), key=str)
    for s in segs:
        MG.segment_ids(s)
    root = Path(out_root).resolve() if out_root else ROOT
    base = MG.CandShardPaths(root).graded["verdicts"].parent
    if segs == [None]:
        suffix = ""
    elif len(segs) == 1:
        suffix = "." + str(segs[0])
    else:
        suffix = "." + UNION_PREFIX + "_".join(sorted(str(s) for s in segs))
    out = {"pairs": base / f"{Path(PAIRS_NAME).stem}{suffix}.jsonl",
           "receipt": base / f"{Path(RECEIPT_NAME).stem}{suffix}.json",
           "yield": base / f"{Path(YIELD_NAME).stem}{suffix}.json"}
    refuse_frozen_collision(segs, out)
    return out


def refuse_frozen_collision(segs, out) -> None:
    """The hard assert. Anything but segment 1 alone that lands on pairs.jsonl or
    r3_pair_yield_result.json is refused BEFORE a byte is written: those two are the preserved
    record of a REJECTED gate application (D91) and are never edited."""
    if list(segs) == [None]:
        return
    if out["pairs"].name == PAIRS_NAME or out["yield"].name == YIELD_NAME:
        raise SystemExit(
            f"PAIR OUTPUT REFUSED — segments {segs} resolved to the FROZEN segment-1 names "
            f"{out['pairs'].name} / {out['yield'].name}. Those two artifacts are the preserved "
            "record of a REJECTED gate application (D91) and are never edited. No file was written.")


def sha_bin(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_text(path) -> str:
    """Universal-newline decoded — the rule scripts/r3_cand_protocol.py pins python modules with."""
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _read_jsonl(path) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines()
            if ln.strip()]


# --- pins --------------------------------------------------------------------

def assert_pins(items: list[dict]) -> dict:
    """Every pin, before anything is read. A mismatch is a different measurement, not an update.

    `items` is one entry per input segment: {segment, verdicts, preds, verdicts_sha, preds_sha}.
    A sha of None means OBSERVED-NOT-PINNED — the segment has no pin anywhere and this unit does not
    mint one; the bytes it actually read still land in the receipt."""
    checked = {
        "sft/pref/build_pairs.py": (sha_text(ROOT / "sft/pref/build_pairs.py"), BUILD_PAIRS_SHA256),
        "docs/specs/r3_pair_yield_amendment_01.json": (sha_text(AMENDMENT), AMENDMENT_SHA256),
    }
    for it in items:
        for kind in ("verdicts", "preds"):
            if it[f"{kind}_sha"] is not None:
                checked[str(it[kind])] = (sha_bin(it[kind]), it[f"{kind}_sha"])
    bad = [f"{name}: {got[:12]}.. != pinned {want[:12]}.."
           for name, (got, want) in checked.items() if got != want]
    if bad:
        raise SystemExit("PIN VIOLATION — refusing to emit any pair:\n  " + "\n  ".join(bad))
    amendment = json.loads(AMENDMENT.read_text(encoding="utf-8"))
    if amendment["amends_sha256"] != sha_bin(CONTRACT):
        raise SystemExit(
            f"the amendment claims to amend {CONTRACT.name} at {amendment['amends_sha256'][:12]}.. "
            f"but that file is {sha_bin(CONTRACT)[:12]}..")
    return amendment


# --- projection (rename/select only) -----------------------------------------

def project(verdict_rows: list[dict], pred_rows: list[dict]) -> list[dict]:
    """Graded rows + candidate rows -> build_pairs' candidate schema.

    The join key is the whole adapter: (problem_id, sample_idx) IS (prompt_id, candidate_idx).
    Every joined row is checked against the completion_sha256 the grader recorded, so two artifacts
    from different runs cannot be silently fused into one pair set."""
    by_key = {(v["problem_id"], v["sample_idx"]): v for v in verdict_rows}
    out = []
    for r in pred_rows:
        key = (r["prompt_id"], r["candidate_idx"])
        v = by_key.pop(key, None)
        if v is None:
            raise SystemExit(f"candidate {key} has no verdict row — the two artifacts disagree")
        got = hashlib.sha256(r["completion"].encode("utf-8")).hexdigest()
        if got != v["completion_sha256"]:
            raise SystemExit(f"candidate {key}: completion sha {got[:12]}.. != the graded "
                             f"{v['completion_sha256'][:12]}.. — these are different completions")
        row = {k: r[k] for k in PROJECTED_KEYS}
        row["signals"] = {k: bool(v["signals"][k]) for k in BP.SIGNAL_KEYS}
        out.append(row)
    if by_key:
        raise SystemExit(f"{len(by_key)} graded row(s) have no candidate row, e.g. "
                         f"{sorted(by_key)[0]}")
    return out


# --- diagnostics (REPORT-ONLY under D36/D72 — these may never gate) -----------

def _tiers(cands: list[dict]) -> dict:
    """problem_id -> the set of DISTINCT composites, using build_pairs' own composite()."""
    per: dict = {}
    for c in cands:
        per.setdefault(c["prompt_id"], set()).add(BP.composite(c["signals"]))
    return per


def diagnostics(cands: list[dict], pairs: list[dict]) -> tuple:
    """(report_only, pre_cap_pair_count, cap_dropped). The <=4/prompt cap is build_pairs'; what is
    recomputed here is only how many pairs it declined to emit, from the same composite() it used."""
    tiers = _tiers(cands)
    pre_cap = cap_dropped = tie_dropped = 0
    for comps in tiers.values():
        n = len(comps)
        if n < 2:
            tie_dropped += 1
            continue
        possible = n * (n - 1) // 2
        pre_cap += possible
        cap_dropped += max(0, possible - 4)

    by_problem_completions: dict = {}
    by_problem_pass: dict = {}
    for c in cands:
        by_problem_completions.setdefault(c["prompt_id"], []).append(c["completion"])
        by_problem_pass[c["prompt_id"]] = (by_problem_pass.get(c["prompt_id"], False)
                                           or bool(c["signals"]["tests_passed"]))
    per_problem_pairs: dict = {}
    for p in pairs:
        per_problem_pairs[p["prompt_id"]] = per_problem_pairs.get(p["prompt_id"], 0) + 1

    empty = sum(1 for c in cands if not c["completion"].strip())
    distinct = [len(set(v)) for v in by_problem_completions.values()]
    report_only = {
        "status": "REPORT-ONLY under D36 and D72 — never a pass/fail criterion, here or later",
        "empty_completion_rate": round(empty / len(cands), 6) if cands else 0.0,
        "median_distinct_completions_per_problem": (
            round(statistics.median(distinct), 4) if distinct else 0.0),
        "median_pairs_per_contributing_problem": (
            round(statistics.median(per_problem_pairs.values()), 4) if per_problem_pairs else 0.0),
        "adjacent_rung_pair_count": sum(1 for p in pairs if p["kind"] == "adjacent"),
        "both_fail_problem_count": sum(1 for pid in per_problem_pairs if not by_problem_pass[pid]),
        "tie_dropped_prompt_count": tie_dropped,
        "cap_dropped_pair_count": cap_dropped,
    }
    return report_only, pre_cap, cap_dropped


# --- emission ----------------------------------------------------------------

def _cand_id(problem_id: str, idx: int) -> str:
    return f"{problem_id}#{idx}"


def to_rows(pairs: list[dict], prompts: dict, amendment_id: str) -> list[dict]:
    """build_pairs' pair records -> the committed row shape, sorted deterministically."""
    rows = []
    for p in pairs:
        pid = p["prompt_id"]
        rows.append({
            "problem_id": pid,
            "chosen_id": _cand_id(pid, p["chosen"]["candidate_idx"]),
            "rejected_id": _cand_id(pid, p["rejected"]["candidate_idx"]),
            "chosen_composite": list(p["chosen"]["composite"]),
            "rejected_composite": list(p["rejected"]["composite"]),
            "prompt": prompts[pid],
            "chosen": p["chosen"]["completion"],
            "rejected": p["rejected"]["completion"],
            "chosen_signals": p["chosen"]["signals"],
            "rejected_signals": p["rejected"]["signals"],
            "source": p["source"],
            "family": p["family"],
            "rung_delta": p["rung_delta"],
            "kind": p["kind"],
            "prompt_has_pass": p["prompt_has_pass"],
            "provenance": {"rule": "D33", "amendment_id": amendment_id,
                           "implemented_by": "sft/pref/build_pairs.py"},
        })
    rows.sort(key=lambda r: (r["problem_id"], r["chosen_id"], r["rejected_id"]))
    return rows


def _render_jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def _render_json(obj: dict) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _write(path: Path, blob: bytes) -> bool:
    """Atomic, and a no-op when the bytes already match. Returns True if the file changed."""
    if path.exists() and path.read_bytes() == blob:
        return False
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, path)
    return True


# --- the gate ----------------------------------------------------------------

def apply_gate(amendment: dict, pair_count: int, problem_count: int, report_only: dict,
               artifact: str = PAIRS_NAME, segments=(None,)) -> dict:
    """The TWO pre-registered criteria and nothing else. DEGENERATE_MAX and
    DIVERSITY_MIN_MEDIAN_DISTINCT are STRUCK (amendment ruling 2) and carry no verdict."""
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    criteria = amendment["ruling_2_criteria"]["gating_criteria"]
    for key, want in criteria.items():
        if contract[key] != want:
            raise SystemExit(
                f"criterion {key}: amendment says {want}, contract says {contract[key]}")
    observed = {"YIELD_MIN_PAIRS": pair_count, "YIELD_MIN_PROBLEMS": problem_count}
    per_criterion = {k: {"threshold": criteria[k], "observed": observed[k],
                         "pass": observed[k] >= criteria[k]} for k in criteria}
    return {
        "unit": "R3-3c",
        "contract": {"path": "docs/specs/r3_pair_yield_contract.json", "sha256": sha_bin(CONTRACT)},
        "amendment": {"path": "docs/specs/r3_pair_yield_amendment_01.json",
                      "amendment_id": amendment["amendment_id"], "sha256": sha_bin(AMENDMENT)},
        # segment 1 alone keeps R3-3c's exact one-key block, so its REJECT stays byte-reproducible.
        "artifact": ({"path": artifact} if list(segments) == [None] else
                     {"path": artifact, "segments": [str(s) for s in segments]}),
        "gating_criteria": per_criterion,
        "admitted": all(c["pass"] for c in per_criterion.values()),
        "admit_iff": amendment["gate_semantics"]["admit_iff"],
        "struck_from_gating": amendment["ruling_2_criteria"]["struck_from_gating"],
        "struck_note": "STRUCK by the pre-registered amendment (D83): no verdict is attached to "
                       "these keys and none may be attached later",
        "report_only_non_gating": report_only,
        "on_reject": amendment["gate_semantics"]["on_reject"],
    }


# --- driver ------------------------------------------------------------------

def _resolve_inputs(verdicts, preds, out_dir, verdicts_sha, preds_sha, segments, out_root):
    """Either an EXPLICIT input triple (the fixture tests hand-build one) or a SEGMENT SET resolved
    through the map. Never a mix: an explicit path plus a segment name is two answers to one
    question."""
    if verdicts is not None or preds is not None or out_dir is not None:
        if segments is not None or out_root is not None:
            raise SystemExit("explicit --verdicts/--preds/--out-dir and --segment/--out-root are "
                             "two ways to name the same input; pass one or the other")
        d = Path(out_dir)
        return ([{"segment": None, "verdicts": Path(verdicts), "preds": Path(preds),
                  "verdicts_sha": verdicts_sha, "preds_sha": preds_sha}],
                {"pairs": d / PAIRS_NAME, "receipt": d / RECEIPT_NAME, "yield": d / YIELD_NAME},
                [None])
    # CANONICAL ORDER, once, here. `pairs_for` already sorts for the NAME, but the segment list also
    # reaches the receipt and the gate's artifact block, and the read order reaches the projected
    # file — so sorting only the name would leave two passes that differ by argument order agreeing
    # on pairs.jsonl and disagreeing on the yield result. Observed, then fixed.
    segs = sorted(dict.fromkeys(segments if segments is not None else [None]), key=str)
    items = []
    for s in segs:
        v, p = inputs_for(s)
        pin = SEGMENT_PINS.get(s, {})
        items.append({"segment": s, "verdicts": v, "preds": p,
                      "verdicts_sha": pin.get("verdicts"), "preds_sha": pin.get("preds")})
    return items, pairs_for(segs, out_root), segs


def run(verdicts=None, preds=None, out_dir=None, *,
        verdicts_sha: str = VERDICTS_SHA256, preds_sha: str = PREDS_SHA256,
        segments=None, out_root=None) -> dict:
    items, out, segs = _resolve_inputs(verdicts, preds, out_dir, verdicts_sha, preds_sha,
                                       segments, out_root)
    amendment = assert_pins(items)

    # UNION = concatenation, checked. The segments are disjoint by construction (D90) and the
    # projection is 1:1 within each, so the only way a union can be wrong is an id colliding across
    # segments — which would make one problem's candidates span two pools. That is a finding.
    cands: list[dict] = []
    seen_keys: dict[tuple, str] = {}
    for it in items:
        for c in project(_read_jsonl(it["verdicts"]), _read_jsonl(it["preds"])):
            key = (c["prompt_id"], c["candidate_idx"])
            if key in seen_keys:
                raise SystemExit(
                    f"segment {it['segment']!r} repeats candidate {key}, already contributed by "
                    f"segment {seen_keys[key]!r} — the segments are not disjoint and their union "
                    "is not a pool. No pair was written.")
            seen_keys[key] = it["segment"]
            cands.append(c)

    with tempfile.TemporaryDirectory() as td:
        cpath = Path(td) / "r3_cand_projected.jsonl"
        cpath.write_bytes(_render_jsonl(cands))
        raw_out = Path(td) / "pairs_raw.jsonl"
        # verify=False: every projected row already carries `signals`, so build_pairs must not (and
        # cannot) grade anything here. A row missing signals HARD FAILS instead of quietly
        # re-grading through a second verifier invocation.
        report = BP.build(str(cpath), raw_out, verify=False)
        raw = _read_jsonl(raw_out)

    prompts = {p["task_id"]: p["prompt"] for p in poolmod.resolve_pool()}
    missing = sorted({p["prompt_id"] for p in raw} - set(prompts))
    if missing:
        raise SystemExit(f"{len(missing)} paired problem(s) are not in the pool, e.g. {missing[0]}")
    rows = to_rows(raw, prompts, amendment["amendment_id"])

    report_only, pre_cap, cap_dropped = diagnostics(cands, raw)
    per_problem: dict = {}
    for r in rows:
        per_problem[r["problem_id"]] = per_problem.get(r["problem_id"], 0) + 1
    histogram: dict = {}
    for n in per_problem.values():
        histogram[str(n)] = histogram.get(str(n), 0) + 1

    blob = _render_jsonl(rows)
    receipt = {
        "unit": "R3-3c",
        "claim": "R3-3 PREFERENCE PAIRS under D33 as ruled by the pre-registered amendment — an "
                 "INPUT to preference training, NOT an R3 number and NOT compared to any referent",
        "amendment": {"path": "docs/specs/r3_pair_yield_amendment_01.json",
                      "amendment_id": amendment["amendment_id"], "sha256": sha_bin(AMENDMENT)},
        "inputs": {it["verdicts"].name: sha_bin(it["verdicts"]) for it in items}
                  | {it["preds"].name: sha_bin(it["preds"]) for it in items},
        "rule_module": {"path": "sft/pref/build_pairs.py",
                        "sha256": sha_text(ROOT / "sft/pref/build_pairs.py"),
                        "consumed": "UNMODIFIED"},
        "n_candidates": len(cands),
        "n_problems": len({c["prompt_id"] for c in cands}),
        "pre_cap_pair_count": pre_cap,
        "post_cap_pair_count": pre_cap - cap_dropped,
        "final_pair_count": len(rows),
        "contributing_problem_count": len(per_problem),
        "per_problem_pair_histogram": dict(sorted(histogram.items(), key=lambda kv: int(kv[0]))),
        "pairs_per_problem": dict(sorted(per_problem.items())),
        "templated_seq_cap": report["templated_seq_cap"],
        "build_pairs_report": report,
        "report_only": report_only,
        "pairs_sha256": hashlib.sha256(blob).hexdigest(),
    }
    if segs != [None]:                  # segment 1 keeps R3-3c's exact receipt key set
        receipt["segments"] = [str(s) for s in segs]
        receipt["inputs_pinned"] = {str(it["segment"]): it["verdicts_sha"] is not None
                                    for it in items}
    # The recorded artifact path is REPO-relative and derived off the map, so it is the same string
    # whether the pass wrote into the repo or into a temp --out-root. Otherwise the determinism
    # control would byte-differ purely because it ran somewhere else.
    art_rel = (MG.CandShardPaths(ROOT).graded["verdicts"].parent.relative_to(ROOT).as_posix()
               + "/" + out["pairs"].name)
    result = apply_gate(amendment, len(rows), len(per_problem), report_only,
                        artifact=art_rel, segments=segs)

    for p in out.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    changed = [_write(out["pairs"], blob),
               _write(out["receipt"], _render_json(receipt)),
               _write(out["yield"], _render_json(result))]

    print(f"segments={[str(s) for s in segs]} -> {out['pairs']}")
    print(f"                 -> {out['yield']}")
    print(f"pairs={len(rows)} problems={len(per_problem)} pre_cap={pre_cap} "
          f"post_cap={pre_cap - cap_dropped} "
          f"seq_cap_dropped={report['templated_seq_cap']['dropped']} "
          f"admitted={result['admitted']} sha={receipt['pairs_sha256'][:12]}.. "
          f"{'wrote' if any(changed) else 'NO-OP (byte-identical)'}")
    print("  gate:", {k: (v["observed"], v["threshold"], v["pass"])
                      for k, v in result["gating_criteria"].items()})
    print("  report-only (NEVER gating):",
          {k: v for k, v in report_only.items() if k != "status"})
    return receipt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build R3-3 preference pairs under the D33 ruling")
    ap.add_argument("--segment", action="append", dest="segments", default=None,
                    help="REPEATABLE. Each value resolves its verdicts, its preds and the output "
                         "names through r3_cand_merge's map, exactly as the merge, the ingest and "
                         "the grader resolve it. `None` names segment 1 (the map's own key). "
                         "Omit entirely for segment 1 alone.")
    ap.add_argument("--out-root", default=None,
                    help="write the whole resolved tree under this root instead of the repo, so a "
                         "determinism pass never writes in place")
    args = ap.parse_args(argv)
    segs = None if args.segments is None else [segment_key(s) for s in args.segments]
    run(segments=segs, out_root=args.out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
