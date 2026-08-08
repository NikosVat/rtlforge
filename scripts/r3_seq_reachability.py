#!/usr/bin/env python3
"""R3-3n — CAN D87'S REMEDY REACH THE FAMILIES THE SEQ PREFIX OMITS? Arithmetic only.

R3-3m measured that the 64 admitted templated_seq pairs are the alphabetically-first slice of 176,
excluding the fsm and shift families entirely (D100). D87's standing remedy for a cap-bound
shortfall is MORE POOL SESSIONS and nothing else. Whether that remedy CAN restore a missing family
is a bounded arithmetic question: D33 admits at most P pairs per prompt, so the largest original-pair
count any number of further sessions can reach is n_now + P*R over the R unpooled `original`
problems, and the allowance A(n) = floor(C/(1-C)*n) at that ceiling either clears a missing family's
cumulative boundary B_f or it does not. D101 fixes the two branches BEFORE the numbers, and this
script refuses to run until D101 is on disk.

It is a READER. It rebuilds no pair set, re-applies no gate, and touches TEMPLATED_SEQ_CAP, the sort
key and the P1-P4 thresholds not at all. Every input comes through an existing reader: C and P are
located in the rule module by `ast` exactly as scripts/r3_seq_provenance.py locates the sort key,
the sort key itself is imported from that script rather than re-quoted, the pool and the pinned id
lists come off r3_shard_plan.selected_ids through r3_cand_merge's map, and the LEG_A ids come off
r3_cand_overlap.eval_ids. grade_base_4bit.json is re-asserted BY SHA and never opened.

Byte-idempotent by construction: no timestamps, no wall clock, no run ids.

    python scripts/r3_seq_reachability.py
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

import r3_build_pairs as R        # noqa: E402 — the pin/projection reader
import r3_cand_merge as MG        # noqa: E402 — the ONE segment map
import r3_cand_overlap as OV      # noqa: E402 — the LEG_A id reader
import r3_seq_provenance as SQ    # noqa: E402 — the ast sort-key locator, imported not re-quoted
from sft.pref import build_pairs as BP   # noqa: E402 — the D33 rule, consumed UNMODIFIED
from sft.pref import pool as poolmod     # noqa: E402

SEGMENTS = SQ.SEGMENTS                  # the ADMITTED set; the same list the provenance read
DECISIONS = ROOT / "docs/DECISIONS.md"
GRADE_BASE = ROOT / "sft/runs/r3_baseline/grade_base_4bit.json"
GRADE_BASE_SHA256 = "9c3988bb02cc1b931857da5f04c4755c8bc8131f5fbbfc6c6b035dbb88904c18"

SEQ_CAP_FN = SQ.SEQ_CAP_FN              # "_apply_seq_cap"
PROMPT_CAP_FN = "_pairs_for_prompt"     # a NAME; the number it slices with is READ, never copied
CAP_LOCAL = "cap"                       # the local `_apply_seq_cap` binds TEMPLATED_SEQ_CAP to

# The four families already on record (R3-3m/D100). A fifth FAILS this unit rather than widening.
FAMILIES_ON_RECORD = ("counters", "edge", "fsm", "shift")
NON_SEQ_FAMILY = "original"
FAMILY_RULE = (
    "family(problem_id) = SEQ_TOKENS[problem_id.split('_', 1)[0]] when the id's leading "
    "'_'-delimited token is one of the templated_seq generator's family tokens, else "
    f"'{NON_SEQ_FAMILY}'. SEQ_TOKENS is DERIVED at runtime from the resolved pool by mapping each "
    "templated_seq id's leading token to that entry's recorded family; it is asserted to be a "
    "bijection, and the assignment is asserted to reproduce the pool's own source split exactly "
    "(every id the map claims is templated_seq, every id it does not is original)."
)

# CONTEXT ONLY (D101 (e)): the pool-growth amendment's own clearance band, in original pairs per new
# problem. These figures SELECT NOTHING — the branch is decided by n_hard alone.
CLEARANCE_BAND = (0.5, 1.0, 2.6)


# --- the pre-registration gate ------------------------------------------------

def require_d101(path: Path = DECISIONS) -> str:
    """Refuse to compute unless the branch rule is already ruled. A measurement that can pick its
    own branch after seeing the numbers is the post-hoc-criterion move D99 objected to."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise SystemExit(f"REFUSING — cannot read {path}: {e}")
    marker = "D101"
    if marker not in text:
        raise SystemExit(
            f"REFUSING — {path.name} carries no {marker} entry. The seq-prefix BRANCH RULE is "
            "pre-registered BEFORE the arithmetic that selects a branch; without it on disk this "
            "script would be choosing its own criterion after seeing the numbers. Nothing written.")
    block = text[text.index(marker):]
    missing = [b for b in ("BRANCH G", "BRANCH T") if b not in block]
    if missing:
        raise SystemExit(
            f"REFUSING — {path.name}'s {marker} entry does not name {missing}. Both branches must "
            "be fixed in advance or there is no rule to apply. Nothing written.")
    return marker


# --- C and P, located by ast (never a literal, never a fallback) --------------

def _rule_module_ast() -> tuple[Path, ast.Module]:
    _alias, path = SQ._rule_module_path()
    return path, ast.parse(path.read_text(encoding="utf-8"))


def _func(tree: ast.AST, name: str, where: Path) -> ast.FunctionDef:
    fn = next((n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if fn is None:
        raise SystemExit(f"{where.name} has no {name} — the constant it holds could not be located")
    return fn


def read_cap() -> tuple[float, dict]:
    """TEMPLATED_SEQ_CAP as `_apply_seq_cap` actually resolves it: the local it binds, followed
    through the alias its module imports, to the assignment in the module that declares it. Two ast
    hops, no hand-copied 0.35 anywhere on the path, and a hard fail at every hop."""
    path, tree = _rule_module_ast()
    fn = _func(tree, SEQ_CAP_FN, path)
    rhs = next((n.value for n in ast.walk(fn)
                if isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == CAP_LOCAL), None)
    if rhs is None:
        raise SystemExit(f"{SEQ_CAP_FN} does not bind a local `{CAP_LOCAL}` — the cap it applies "
                         "could not be located; refusing to assume 0.35")
    if not (isinstance(rhs, ast.Attribute) and isinstance(rhs.value, ast.Name)):
        raise SystemExit(f"{SEQ_CAP_FN}'s `{CAP_LOCAL}` is {ast.unparse(rhs)}, not an attribute of "
                         "an imported module — the cap's declaring module is unresolvable")
    alias, const = rhs.value.id, rhs.attr

    decl = next((f"{n.module}.{a.name}" for n in ast.walk(tree)
                 if isinstance(n, ast.ImportFrom)
                 for a in n.names if (a.asname or a.name) == alias), None)
    if decl is None:
        raise SystemExit(f"{path.name} does not import anything as `{alias}` — {ast.unparse(rhs)} "
                         "cannot be resolved to a source file")
    mod = sys.modules.get(decl)
    if mod is None:
        raise SystemExit(f"{decl} is not imported — the cap's declaring module could not be located")
    cpath = Path(mod.__file__).resolve()
    val = next((n.value for n in ast.walk(ast.parse(cpath.read_text(encoding="utf-8")))
                if isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == const), None)
    if not (isinstance(val, ast.Constant) and isinstance(val.value, (int, float))
            and not isinstance(val.value, bool)):
        raise SystemExit(f"{cpath.name} does not assign {const} a numeric constant — refusing to "
                         "fall back to a remembered cap")
    return float(val.value), {
        "value": float(val.value),
        "name": const,
        "declared_in": cpath.relative_to(ROOT).as_posix(),
        "used_by": f"{path.relative_to(ROOT).as_posix()}::{SEQ_CAP_FN} as `{ast.unparse(rhs)}`",
        "located_via": "ast, two hops (local -> import alias -> module constant); never a literal",
    }


def read_prompt_cap() -> tuple[int, dict]:
    """D33's <=P pairs/prompt, read as the slice `_pairs_for_prompt` actually truncates with."""
    path, tree = _rule_module_ast()
    fn = _func(tree, PROMPT_CAP_FN, path)
    slices = [n for n in ast.walk(fn)
              if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice)
              and n.slice.lower is None and n.slice.step is None
              and isinstance(n.slice.upper, ast.Constant) and isinstance(n.slice.upper.value, int)]
    if len(slices) != 1:
        raise SystemExit(f"{PROMPT_CAP_FN} has {len(slices)} `[:N]` truncations, expected 1 — the "
                         "per-prompt cap is no longer a single slice; refusing to assume 4")
    s = slices[0]
    return s.slice.upper.value, {
        "value": s.slice.upper.value,
        "declared_in": path.relative_to(ROOT).as_posix(),
        "used_by": f"{PROMPT_CAP_FN} as `{ast.unparse(s)}`",
        "located_via": "ast; never a literal",
        "rule": "D33 — at most P pairs per prompt, which is what bounds n_hard",
    }


# --- the family rule ----------------------------------------------------------

def seq_tokens(pool: list[dict]) -> dict[str, str]:
    """leading id token -> the generator's own family spelling, derived from the pool, asserted to
    be a bijection. `cnt` -> `counters` is a fact about the ids, not a name this script invents."""
    fwd: dict[str, set] = {}
    for p in pool:
        if p["source"] == "templated_seq":
            fwd.setdefault(p["task_id"].split("_", 1)[0], set()).add(p["family"])
    bad = {t: sorted(f) for t, f in fwd.items() if len(f) != 1}
    if bad:
        raise SystemExit(f"the leading id token does not determine the family: {bad}")
    out = {t: f.pop() for t, f in fwd.items()}
    if len(set(out.values())) != len(out):
        raise SystemExit(f"two id tokens map to one family — the rule is not a bijection: {out}")
    return out


def family_of(problem_id: str, tokens: dict[str, str]) -> str:
    return tokens.get(problem_id.split("_", 1)[0], NON_SEQ_FAMILY)


def assert_partition(pool: list[dict], tokens: dict[str, str]) -> dict:
    """The rule is TOTAL on the pool, assigns exactly one family per id, and reproduces the pool's
    own source split. A fifth sequential family fails here rather than widening the measurement."""
    got = sorted(set(tokens.values()))
    if tuple(got) != tuple(sorted(FAMILIES_ON_RECORD)):
        raise SystemExit(
            f"the pool's templated_seq families are {got}, not the {list(FAMILIES_ON_RECORD)} on "
            "record (R3-3m, D100). A family this unit has never measured cannot be folded into a "
            "reachability answer silently — take it to the planning chat.")
    fam = {p["task_id"]: family_of(p["task_id"], tokens) for p in pool}
    if len(fam) != len(pool):
        raise SystemExit(f"the pool lists {len(pool)} entries but only {len(fam)} distinct ids")
    claimed = {pid for pid, f in fam.items() if f != NON_SEQ_FAMILY}
    actual = {p["task_id"] for p in pool if p["source"] == "templated_seq"}
    if claimed != actual:
        raise SystemExit(
            f"the family rule disagrees with the pool's own source split: {len(claimed - actual)} "
            f"id(s) it calls sequential are `original`, {len(actual - claimed)} templated_seq id(s) "
            "it leaves unassigned")
    counts: dict[str, int] = {}
    for f in fam.values():
        counts[f] = counts.get(f, 0) + 1
    return {"rule": FAMILY_RULE,
            "token_to_family": dict(sorted(tokens.items())),
            "pool_problems_per_family": dict(sorted(counts.items())),
            "partition_proved": {"total_over_pool": True, "one_family_per_id": True,
                                 "agrees_with_pool_source_split": True,
                                 "sequential_families_are_exactly_the_four_on_record": True}}


# --- the pair set, pre-cap ----------------------------------------------------

def pre_cap_pairs(segments=SEGMENTS) -> list[dict]:
    """The pairs the D33 rule emits AFTER its <=P/prompt cap and BEFORE the seq cap — the set the
    prefix truncates. Built through r3_build_pairs' own pin/projection path and build_pairs' own
    per-prompt rule; nothing here re-implements a pairing decision, and nothing is written."""
    items = []
    for s in sorted(dict.fromkeys(segments), key=str):
        v, p = R.inputs_for(s)
        pin = R.SEGMENT_PINS.get(s, {})
        items.append({"segment": s, "verdicts": v, "preds": p,
                      "verdicts_sha": pin.get("verdicts"), "preds_sha": pin.get("preds")})
    R.assert_pins(items)
    cands: list[dict] = []
    for it in items:
        cands += R.project(R._read_jsonl(it["verdicts"]), R._read_jsonl(it["preds"]))
    by: dict[str, list[dict]] = {}
    for c in cands:
        by.setdefault(c["prompt_id"], []).append(c)
    pairs: list[dict] = []
    for pid in sorted(by):
        pairs += BP._pairs_for_prompt(by[pid])
    return pairs


def sorted_seq(pairs: list[dict]) -> tuple[list[dict], dict]:
    """The templated_seq pairs in the PINNED order — sorted by the key read out of the source by
    r3_seq_provenance, evaluated rather than re-quoted, so a re-key upstream moves this too."""
    key_info = SQ.locate_sort_key()
    key = eval(key_info["expression"], {"__builtins__": {}})   # noqa: S307 — repo source, not input
    return sorted([p for p in pairs if p["source"] == "templated_seq"], key=key), key_info


# --- the arithmetic -----------------------------------------------------------

def allowance(n_orig: int, cap: float) -> int:
    """A(n) = floor(C/(1-C) * n). `cap` is a PARAMETER: the caller passes the ast-read value, so a
    different C in source moves every number below it."""
    return int(math.floor(cap / (1 - cap) * n_orig))


def min_n_orig(boundary: int, cap: float) -> int:
    """The smallest n with A(n) >= boundary. Closed form, then corrected by evaluating A itself, so
    float rounding can never make this disagree with the function that decides the branch."""
    n = max(0, math.ceil(boundary * (1 - cap) / cap))
    while allowance(n, cap) < boundary:
        n += 1
    while n and allowance(n - 1, cap) >= boundary:
        n -= 1
    return n


def branch(a_hard: int, absent_boundaries: dict) -> str:
    """D101, as a PURE function of (A(n_hard), {B_f}) — G iff growth's best case completes at least
    one currently-absent family, T otherwise. It reads nothing the artifact does not print."""
    return "G" if any(a_hard >= b for b in absent_boundaries.values()) else "T"


# --- the report ---------------------------------------------------------------

def measure(segments=SEGMENTS) -> tuple[Path, dict]:
    require_d101()
    cap, cap_info = read_cap()
    prompt_cap, p_info = read_prompt_cap()

    pool = poolmod.resolve_pool()
    tokens = seq_tokens(pool)
    partition = assert_partition(pool, tokens)

    segs = sorted(dict.fromkeys(segments), key=str)
    pairs = pre_cap_pairs(segs)
    seq, key_info = sorted_seq(pairs)
    n_now = sum(1 for p in pairs if p["source"] != "templated_seq")
    fams = [family_of(p["prompt_id"], tokens) for p in seq]
    observed = sorted(set(fams))
    if tuple(observed) != tuple(sorted(FAMILIES_ON_RECORD)):
        raise SystemExit(f"the {len(seq)} pre-cap seq pairs span families {observed}, not the "
                         f"{list(FAMILIES_ON_RECORD)} on record — a fifth family FAILS this unit")

    boundary = {f: max(i for i, g in enumerate(fams, 1) if g == f) for f in observed}
    per_family = {f: fams.count(f) for f in observed}
    a_now = allowance(n_now, cap)
    kept = {f: sum(1 for g in fams[:a_now] if g == f) for f in observed}
    absent = {f: boundary[f] for f in observed if kept[f] == 0}
    present = sorted(f for f in observed if kept[f])

    pooled: set = set()
    for s in segs:
        pooled |= set(MG.segment_ids(s))
    unpooled_orig = sorted({p["task_id"] for p in pool if p["source"] == "original"} - pooled)
    n_unpooled = len(unpooled_orig)
    n_hard = n_now + prompt_cap * n_unpooled
    a_hard = allowance(n_hard, cap)
    chosen = branch(a_hard, absent)

    eval_ids = OV.eval_ids()
    eval_fam: dict[str, int] = {}
    for i in eval_ids:
        f = family_of(i, tokens)
        eval_fam[f] = eval_fam.get(f, 0) + 1
    trained = set(present) | {NON_SEQ_FAMILY}          # the admitted set's own family coverage

    out = R.pairs_for(segs)["pairs"]
    got = hashlib.sha256(GRADE_BASE.read_bytes()).hexdigest()
    if got != GRADE_BASE_SHA256:
        raise SystemExit(f"{GRADE_BASE.name} is {got[:12]}.., pinned {GRADE_BASE_SHA256[:12]}..")

    return out, {
        "unit": "R3-3n",
        "claim": "ARITHMETIC ONLY — whether D87's remedy (MORE POOL SESSIONS) can complete a "
                 "sequential family the seq prefix currently omits. No pair set was rebuilt, no "
                 "gate re-applied, TEMPLATED_SEQ_CAP untouched, the sort key NOT re-keyed, the "
                 "P1-P4 thresholds UNCHANGED. None of these numbers is an R3 number and none may "
                 "be placed beside base@4bit.",
        "rule": "D101 (docs/DECISIONS.md), pre-registered BEFORE this script existed",
        "segments": [str(s) for s in segs],
        "inputs": {out.name: hashlib.sha256(out.read_bytes()).hexdigest(),
                   GRADE_BASE.relative_to(ROOT).as_posix(): got},
        "grade_base_note": "RE-ASSERTED BY SHA ONLY. Its contents are never opened here: LEG_A "
                           "problem ids come from r3_cand_overlap.eval_ids, and no grade enters "
                           "any computation in this artifact.",
        "constants": {"C": cap_info, "P": p_info, "sort_key": key_info},
        "family_rule": partition,
        "pre_cap_seq_order": {
            "n_pre_cap_seq_pairs": len(seq),
            "n_pre_cap_pairs": len(pairs),
            "order": "the pinned sort key, ascending; the cap keeps the PREFIX and drops the tail",
            "family_runs": [{"family": f, "n": per_family[f], "cumulative_boundary_B_f": boundary[f]}
                            for f in sorted(observed, key=lambda x: boundary[x])],
            "per_family": {f: {"count": per_family[f], "B_f": boundary[f], "kept": kept[f],
                               "dropped": per_family[f] - kept[f],
                               "complete_in_prefix": a_now >= boundary[f]}
                           for f in sorted(observed)},
            "allowance_applied": a_now,
        },
        "reachability": {
            "n_now": n_now,
            "R_unpooled_original_problems": n_unpooled,
            "P": prompt_cap,
            "C": cap,
            "A_n_now": a_now,
            "n_hard": n_hard,
            "n_hard_formula": "n_now + P*R — the largest original-pair count any number of further "
                              "pool sessions can produce, because D33 admits at most P pairs per "
                              "prompt. It assumes NO yield model.",
            "A_n_hard": a_hard,
            "A_formula": "floor(C/(1-C) * n_orig)",
            "unpooled_original_problem_ids": unpooled_orig,
        },
        "absent_families": {
            f: {"B_f": b, "A_n_hard": a_hard, "reachable_at_n_hard": a_hard >= b,
                "min_n_orig_for_B_f": min_n_orig(b, cap),
                "min_n_orig_reachable": min_n_orig(b, cap) <= n_hard}
            for f, b in sorted(absent.items())},
        "clearance_band_context": {
            "not_a_yield_model": True,
            "note": "CONTEXT ONLY. These are the pool-growth amendment's own clearance figures in "
                    "original pairs per new problem. They SELECT NOTHING — the branch is decided "
                    "by n_hard alone. 2.619 was ONE observation at n=21 and is not a validated "
                    "rate (docs/STATE.md Open risks).",
            "rates": [{"original_pairs_per_new_problem": r,
                       "n_orig_projected": n_now + int(math.floor(r * n_unpooled)),
                       "A_projected": allowance(n_now + int(math.floor(r * n_unpooled)), cap),
                       "families_completed": sorted(
                           f for f, b in boundary.items()
                           if allowance(n_now + int(math.floor(r * n_unpooled)), cap) >= b)}
                      for r in CLEARANCE_BAND]},
        "leg_a_composition": {
            "n_rows": len(eval_ids),
            "source": "r3_cand_overlap.eval_ids() — the 197 leg-A referent ids. COUNTS ONLY; no "
                      "grade is read, here or anywhere in this artifact.",
            "problems_per_family": dict(sorted(eval_fam.items())),
            "families_in_eval_absent_from_the_training_input": sorted(set(eval_fam) - trained),
            "training_input_families": sorted(trained),
        },
        "branch": chosen,
        "branch_decision": {
            "rule": "D101 — BRANCH G iff A(n_hard) >= B_f for at least one currently-absent family",
            "absent_families": sorted(absent),
            "comparison": "; ".join(f"A(n_hard)={a_hard} {'>=' if a_hard >= b else '<'} B_{f}={b}"
                                    for f, b in sorted(absent.items()))
                          or "no family is absent from the prefix",
            "selected": chosen,
            "means": ("GROW BEFORE TRAINING — growth can complete a currently-missing family"
                      if chosen == "G" else
                      "TRAIN ON THE ADMITTED SET AS-IS — growth cannot complete any missing family "
                      "even in its best case, so the composition is a pre-registered LIMITATION, "
                      "and the per-family breakdown of BOTH arms is a DESCRIPTIVE secondary"),
        },
    }


def run(segments=SEGMENTS) -> Path:
    pairs_path, report = measure(segments)
    out = pairs_path.parent / f"seq_reachability.{SQ._tag(pairs_path.name)}.json"
    blob = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
    changed = not (out.exists() and out.read_bytes() == blob)
    if changed:
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, out)

    r, b = report["reachability"], report["branch_decision"]
    print(f"segments={report['segments']} -> {out} "
          f"{'wrote' if changed else 'NO-OP (byte-identical)'}")
    print(f"C={r['C']} (ast, {report['constants']['C']['declared_in']})  "
          f"P={r['P']} (ast, {report['constants']['P']['used_by']})")
    print(f"n_now={r['n_now']} R={r['R_unpooled_original_problems']} A(n_now)={r['A_n_now']}  ->  "
          f"n_hard={r['n_hard']} A(n_hard)={r['A_n_hard']}")
    for f, d in report["absent_families"].items():
        print(f"  absent {f}: B_f={d['B_f']} reachable_at_n_hard={d['reachable_at_n_hard']} "
              f"min_n_orig={d['min_n_orig_for_B_f']}")
    print(f"BRANCH {report['branch']} — {b['comparison']}")
    print(f"  sha256={hashlib.sha256(blob).hexdigest()[:12]}..")
    return out


if __name__ == "__main__":
    run()
