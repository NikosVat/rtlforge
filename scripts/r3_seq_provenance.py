#!/usr/bin/env python3
"""R3-3m — MEASURE what the templated_seq prefix actually selects. Nothing is rebuilt.

D99's ruling records that WHICH templated_seq pairs survive the 0.35 cap is decided by sort order
alone: `_apply_seq_cap` keeps every original and truncates a deterministically sorted seq list to a
PREFIX of length floor(0.35/0.65 * n_orig). That is an acceptable selection rule only if the order
is independent of anything correlated with the P1-P4 outcome — an independence that has been
ASSUMED and never measured. This script measures the selection: what the sort key IS (read out of
the source at runtime, never hand-copied), what the prefix covers, and how concentrated it is.

It is a READER. It opens the admitted union pair artifact and its receipt through the ONE map
(r3_cand_merge.CandShardPaths, as r3_build_pairs resolves them), applies no gate, rebuilds no pair,
and touches TEMPLATED_SEQ_CAP not at all. Byte-idempotent by construction: no timestamps, no wall
clock, no run ids — re-running it on the same artifacts rewrites nothing.

    python scripts/r3_seq_provenance.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_build_pairs as R    # noqa: E402 — the resolver; every path comes off its map
import r3_cand_merge as MG    # noqa: E402
from sft.pref import pool as poolmod  # noqa: E402

# The ADMITTED set (D99): segment 1 + pool_growth_01. Spelled as the map's own keys, never as paths.
SEGMENTS: list[str | None] = [None, "pool_growth_01"]
SEQ_CAP_FN = "_apply_seq_cap"          # a NAME. The expression it sorts on is read, never copied.
PROMPT_CAP = 4                          # D33's <=4 pairs/prompt, for the utilisation read-out
TOP_N = 5


# --- locating the sort key (read at runtime; a hand-copy would be the bug) -----

def _rule_module_path() -> tuple[str, Path]:
    """The rule module, located BY READING scripts/r3_build_pairs.py — the file that consumes it.
    Returns (alias, path). Fails loudly rather than guessing sft/pref/build_pairs.py."""
    src = (ROOT / "scripts/r3_build_pairs.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and node.module == "sft.pref":
            for a in node.names:
                if a.name == "build_pairs":
                    mod = sys.modules.get("sft.pref.build_pairs")
                    if mod is None:                       # imported by r3_build_pairs on import
                        raise SystemExit("sft.pref.build_pairs is not imported — cannot locate it")
                    return a.asname or a.name, Path(mod.__file__).resolve()
    raise SystemExit("scripts/r3_build_pairs.py does not import sft.pref.build_pairs — the rule "
                     "module could not be located; refusing to hand-copy a sort key")


def _field_path(node: ast.AST) -> str:
    """p["chosen"]["candidate_idx"] -> 'chosen.candidate_idx'. Anything else is not a field read."""
    parts = []
    while isinstance(node, ast.Subscript):
        key = node.slice
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            raise SystemExit(f"sort key element is not a plain field read: {ast.unparse(node)}")
        parts.append(key.value)
        node = node.value
    if not isinstance(node, ast.Name) or not parts:
        raise SystemExit(f"sort key element is not a field read off the pair row: {ast.dump(node)}")
    return ".".join(reversed(parts))


def locate_sort_key() -> dict:
    """The ordering `_apply_seq_cap` ACTUALLY uses, extracted from its ast. If the sorted() call or
    its key lambda cannot be found, this fails — it never falls back to a remembered tuple."""
    alias, path = _rule_module_path()
    fn = next((n for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
               if isinstance(n, ast.FunctionDef) and n.name == SEQ_CAP_FN), None)
    if fn is None:
        raise SystemExit(f"{path.name} has no {SEQ_CAP_FN} — the cap's ordering could not be found")
    calls = [n for n in ast.walk(fn)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sorted"
             and any(kw.arg == "key" and isinstance(kw.value, ast.Lambda) for kw in n.keywords)]
    if len(calls) != 1:
        raise SystemExit(f"{SEQ_CAP_FN} has {len(calls)} sorted(key=lambda ...) calls, expected 1 — "
                         "the ordering is no longer a single expression")
    lam = next(kw.value for kw in calls[0].keywords if kw.arg == "key")
    body = lam.body
    if not isinstance(body, ast.Tuple):
        raise SystemExit(f"{SEQ_CAP_FN}'s sort key is not a tuple: {ast.unparse(body)}")
    return {
        "rule_module": path.relative_to(ROOT).as_posix(),
        "located_via": f"scripts/r3_build_pairs.py imports it as `{alias}`",
        "function": SEQ_CAP_FN,
        "expression": ast.unparse(lam),
        "fields": [_field_path(e) for e in body.elts],
        "direction": "ascending; the cap keeps the PREFIX of this order and drops the tail",
        "selection_criterion": "SORT ORDER ONLY — no quality, difficulty or coverage term appears "
                               "in the key; this is the fact D99 says is unmeasured",
    }


# --- reading the admitted artifacts (through the map, never a literal) --------

def _tag(name: str) -> str:
    """'pairs.union_None_pool_growth_01.jsonl' -> 'union_None_pool_growth_01'. The canonical segment
    set is whatever r3_build_pairs already put in the name, so the two files cannot disagree."""
    return name[len("pairs."):-len(".jsonl")]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hist(counts: dict) -> dict:
    h: dict = {}
    for n in counts.values():
        h[str(n)] = h.get(str(n), 0) + 1
    return dict(sorted(h.items(), key=lambda kv: int(kv[0])))


def _per_problem(rows: list[dict]) -> dict:
    per: dict = {}
    for r in rows:
        per[r["problem_id"]] = per.get(r["problem_id"], 0) + 1
    return dict(sorted(per.items()))


def measure(segments=SEGMENTS) -> tuple[Path, dict]:
    out = R.pairs_for(segments)
    pairs_path, receipt_path = out["pairs"], out["receipt"]
    rows = [json.loads(ln) for ln in pairs_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()]
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    orig = [r for r in rows if r["source"] != "templated_seq"]
    seq = [r for r in rows if r["source"] == "templated_seq"]
    cap = poolmod.TEMPLATED_SEQ_CAP
    allowance = int(math.floor(cap / (1 - cap) * len(orig)))
    if allowance != receipt["templated_seq_cap"]["max_templated_seq_allowed"]:
        raise SystemExit(f"allowance recomputed as {allowance} but the receipt records "
                         f"{receipt['templated_seq_cap']['max_templated_seq_allowed']} — the pair "
                         "artifact and its receipt describe different builds")

    # which segment each problem came from — off the pinned id lists, the same map the build used
    seg_of: dict = {}
    for s in segments:
        for pid in MG.segment_ids(s):
            if pid in seg_of:
                raise SystemExit(f"problem {pid} appears in two segments ({seg_of[pid]!r} and "
                                 f"{s!r}) — the segments are not disjoint")
            seg_of[pid] = str(s)
    unknown = sorted({r["problem_id"] for r in rows} - set(seg_of))
    if unknown:
        raise SystemExit(f"{len(unknown)} paired problem(s) are in no segment, e.g. {unknown[0]}")

    per_orig, per_seq, per_all = _per_problem(orig), _per_problem(seq), _per_problem(rows)
    p_orig, p_seq = set(per_orig), set(per_seq)
    top = sorted(per_seq.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_N]

    return pairs_path, {
        "unit": "R3-3m",
        "claim": "MEASUREMENT ONLY of what the templated_seq PREFIX selects (D99). No pair set was "
                 "rebuilt, no gate was re-applied, TEMPLATED_SEQ_CAP is untouched at 0.35 (D87). "
                 "None of these numbers is an R3 number and none may be placed beside base@4bit.",
        "segments": [str(s) for s in segments],
        "inputs": {pairs_path.name: _sha(pairs_path), receipt_path.name: _sha(receipt_path)},
        "sort_key": locate_sort_key(),
        "counts": {
            "n_pairs": len(rows),
            "n_original": len(orig),
            "n_templated_seq": len(seq),
            "seq_share": round(len(seq) / len(rows), 6) if rows else 0.0,
            "cap": cap,
            "allowance": allowance,
            "allowance_computed_from_n_orig": len(orig),
            "allowance_formula": "floor(cap / (1 - cap) * n_orig)",
            "pre_cap_templated_seq": receipt["templated_seq_cap"]["pre_cap_templated_seq"],
            "dropped_by_the_cap": receipt["templated_seq_cap"]["dropped"],
            "prefix_is_saturated": len(seq) == allowance,
        },
        "coverage": {
            "problems_original": len(p_orig),
            "problems_templated_seq": len(p_seq),
            "problems_both": len(p_orig & p_seq),
            "problems_total": len(p_orig | p_seq),
            "seq_only_problems": sorted(p_seq - p_orig),
        },
        "per_problem_pair_histogram": {
            "original": _hist(per_orig),
            "templated_seq": _hist(per_seq),
            "all": _hist(per_all),
            "note": "counts are over the FINAL admitted pairs, i.e. AFTER both the <=4/prompt cap "
                    "and the seq prefix truncation",
        },
        "prompt_cap_utilisation": {
            "cap": PROMPT_CAP,
            "prompts_at": {str(n): sum(1 for c in per_all.values() if c == n)
                           for n in range(PROMPT_CAP, 0, -1)},
            "prompts_at_the_cap_share": (round(sum(1 for c in per_all.values() if c == PROMPT_CAP)
                                               / len(per_all), 6) if per_all else 0.0),
        },
        "prefix_concentration": {
            "n_selected": len(seq),
            "distinct_problems": len(p_seq),
            f"top_{TOP_N}": [{"problem_id": pid, "count": n} for pid, n in top],
            f"top_{TOP_N}_share": round(sum(n for _, n in top) / len(seq), 6) if seq else 0.0,
        },
        "segment_attribution": {
            "original": {pid: seg_of[pid] for pid in sorted(p_orig)},
            "templated_seq": {pid: seg_of[pid] for pid in sorted(p_seq)},
            "per_segment_pair_counts": {
                cls: {seg: sum(1 for r in rws if seg_of[r["problem_id"]] == seg)
                      for seg in sorted({seg_of[r["problem_id"]] for r in rws})}
                for cls, rws in (("original", orig), ("templated_seq", seq))},
        },
    }


def run(segments=SEGMENTS) -> Path:
    pairs_path, report = measure(segments)
    out = pairs_path.parent / f"seq_provenance.{_tag(pairs_path.name)}.json"
    blob = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
    changed = not (out.exists() and out.read_bytes() == blob)
    if changed:
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, out)

    c, cov, con = report["counts"], report["coverage"], report["prefix_concentration"]
    print(f"segments={report['segments']} -> {out} "
          f"{'wrote' if changed else 'NO-OP (byte-identical)'}")
    print(f"sort_key={report['sort_key']['fields']}  (located in "
          f"{report['sort_key']['rule_module']}::{report['sort_key']['function']})")
    print(f"pairs={c['n_pairs']} original={c['n_original']} seq={c['n_templated_seq']} "
          f"share={c['seq_share']:.4f} allowance={c['allowance']} from n_orig={c['n_original']} "
          f"saturated={c['prefix_is_saturated']}")
    print(f"coverage: original {cov['problems_original']} problems, seq "
          f"{cov['problems_templated_seq']}, both {cov['problems_both']}, "
          f"seq-only {len(cov['seq_only_problems'])}")
    print(f"prefix concentration: {con['n_selected']} pairs over {con['distinct_problems']} "
          f"problems, top-{TOP_N} share {con[f'top_{TOP_N}_share']:.4f}")
    print(f"  sha256={hashlib.sha256(blob).hexdigest()[:12]}..")
    return out


if __name__ == "__main__":
    run()
