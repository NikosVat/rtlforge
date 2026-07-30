"""R3 STEP 3 — preference-pair construction (offline, hermetic verifier, no GPU).

Grounding enters R3 as PREFERENCE: for each prompt the BASE model is SAMPLED k times
(kernel_r3, sampled decode) and EVERY candidate is graded by the hermetic R0 verifier
(--network none, hard timeout). A pair is (chosen, rejected) where chosen scores STRICTLY
higher on a locked composite. The thesis mechanism (see DECISIONS): preference can learn
from PARTIAL progress (compiles vs fails) where SFT needed a fully correct trace — which is
exactly why the 91 both_fail problems were unreachable by imitation. So we deliberately
RETAIN adjacent-rung pairs and report how many pairs come from prompts where NO candidate
reached tests_passed; that number is the argument.

COMPOSITE SCORE (lexicographic, exactly this order — DECISIONS-locked):
  1. ladder rung : tests_passed(3) > simulates(2) > compiles(1) > fails(0)
  2. synthesizes : true > false        (parallel signal; lower priority => never overrides rung)
  3. latches==0  : no latch > latch    (penalty)

PAIRING RULES:
  * a pair requires STRICTLY different composite; ties produce nothing;
  * drop any prompt whose k candidates all share one composite (no signal);
  * cap <=4 pairs per prompt (prolific prompts cannot dominate);
  * prefer maximally-separated pairs, but ALSO retain adjacent-rung pairs; report the share;
  * templated_seq pairs are capped at <=35% of the FINAL pairs (pool.TEMPLATED_SEQ_CAP) so
    R3 cannot become R2f-by-another-route;
  * deterministic ordering + idempotent rebuild (byte-identical on re-run given --seed).

VERIFICATION: a candidate that already carries `signals` (pre-graded fixtures, or the
in-container grading step) is used as-is; otherwise it is graded here via the hermetic R0
verifier (needs iverilog/vvp/yosys => the verifier container; the host lacks yosys). The
fixture/host path is pre-graded, so it is deterministic and yosys-free.

CLI (DoD runs the fixture path):
  python -m sft.pref.build_pairs --seed 20260729 --out sft/data/r3_pairs.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from sft.pref import pool as poolmod
from sft.pref.validate_candidates import structural as _structural

ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURE_CANDS = ROOT / "sft/pref/fixtures/r3_candidates.fixture.jsonl"
SEED = 20260729
SIGNAL_KEYS = ("compiles", "simulates", "tests_passed", "synthesizes", "latches_inferred")


# --- composite score ---------------------------------------------------------

def rung(sig: dict) -> int:
    if sig["tests_passed"]:
        return 3
    if sig["simulates"]:
        return 2
    if sig["compiles"]:
        return 1
    return 0


def composite(sig: dict) -> tuple[int, int, int]:
    """Lexicographic: (rung, synthesizes, no-latch). Higher is better."""
    return (rung(sig), int(bool(sig["synthesizes"])), int(not sig["latches_inferred"]))


# --- verification (hermetic; only for candidates lacking `signals`) ----------

def _resolve_testbench(prompt_id: str, pool_by_id: dict) -> str:
    """Originals carry a testbench; templated_seq are rebuilt from the seqgen record."""
    entry = pool_by_id[prompt_id]
    if entry["source"] == "original":
        return entry["testbench"]
    # templated_seq: rebuild the self-checking TB in-container (needs the full seqgen rec)
    from sft.gen.seqgen import build_tb, design_from_record
    for r in poolmod._read_jsonl(poolmod.SEQ_POOL):
        if r["task_id"] == prompt_id:
            return build_tb(design_from_record(r))
    raise KeyError(f"no seqgen record to rebuild testbench for {prompt_id}")


def verify_signals(cand: dict, pool_by_id: dict, *, timeout_s: float = 10.0) -> dict:
    """Grade one candidate through the hermetic R0 verifier -> signals dict."""
    from bake.prompts import extract_rtl
    from eval.harness import grade_problem
    rtl, abstained = extract_rtl(cand["completion"])
    tb = _resolve_testbench(cand["prompt_id"], pool_by_id)
    g = grade_problem({"id": cand["prompt_id"], "testbench": tb}, rtl or "",
                      abstained=abstained, timeout_s=timeout_s)
    return g["signals"]


def _ensure_signals(cands: list[dict], *, verify: bool, timeout_s: float) -> list[dict]:
    need = [c for c in cands if "signals" not in c]
    if need and not verify:
        raise SystemExit(
            f"{len(need)} candidate(s) lack `signals` and --no-verify was set. Pre-grade "
            "them (fixtures) or run in the verifier container with verification enabled.")
    if need:
        pool_by_id = {p["task_id"]: p for p in poolmod.resolve_pool()}
        for c in need:
            c["signals"] = verify_signals(c, pool_by_id, timeout_s=timeout_s)
    return cands


# --- pairing -----------------------------------------------------------------

def _pairs_for_prompt(cands: list[dict]) -> list[dict]:
    """Deterministic <=4 pairs for one prompt's candidates. Returns [] if no signal."""
    scored = sorted(cands, key=lambda c: c["candidate_idx"])
    for c in scored:
        c["_comp"] = composite(c["signals"])
        c["_rung"] = rung(c["signals"])
    tiers: dict = {}                       # composite -> representative (lowest idx)
    for c in scored:
        tiers.setdefault(c["_comp"], c)
    if len(tiers) < 2:
        return []                          # all candidates equal => no preference signal
    reps = [tiers[co] for co in sorted(tiers, reverse=True)]   # best -> worst
    n = len(reps)
    maxsep = (0, n - 1)
    adjacent = [(i, i + 1) for i in range(n - 1) if reps[i]["_rung"] - reps[i + 1]["_rung"] == 1]
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    def rdelta(p):
        return reps[p[0]]["_rung"] - reps[p[1]]["_rung"]
    remaining = sorted((p for p in all_pairs if p != maxsep and p not in adjacent),
                       key=lambda p: (-rdelta(p), p[0], p[1]))
    ordered: list = []
    for p in [maxsep, *adjacent, *remaining]:
        if p not in ordered:
            ordered.append(p)
    prompt_has_pass = any(c["_rung"] == 3 for c in scored)
    out = []
    for i, j in ordered[:4]:               # cap <=4 per prompt
        hi, lo = reps[i], reps[j]
        d = hi["_rung"] - lo["_rung"]
        kind = "adjacent" if d == 1 else ("same_rung" if d == 0 else "distant")
        out.append({
            "prompt_id": hi["prompt_id"], "source": hi["source"],
            "family": hi.get("family", "unknown"),
            "chosen": _side(hi), "rejected": _side(lo),
            "rung_delta": d, "kind": kind, "prompt_has_pass": prompt_has_pass,
        })
    return out


def _side(c: dict) -> dict:
    return {"candidate_idx": c["candidate_idx"], "completion": c["completion"],
            "rung": c["_rung"], "composite": list(c["_comp"]),
            "signals": {k: bool(c["signals"][k]) for k in SIGNAL_KEYS}}


def _apply_seq_cap(pairs: list[dict]) -> tuple[list[dict], dict]:
    """Keep templated_seq pairs to <=35% of the FINAL set. With n_orig originals kept,
    max seq x satisfies x <= cap*(n_orig+x) => x <= cap/(1-cap)*n_orig. Drop lowest-
    priority seq pairs (by prompt_id, candidate indices) deterministically."""
    cap = poolmod.TEMPLATED_SEQ_CAP
    orig = [p for p in pairs if p["source"] != "templated_seq"]
    seq = [p for p in pairs if p["source"] == "templated_seq"]
    max_seq = int(math.floor(cap / (1 - cap) * len(orig)))
    seq_sorted = sorted(seq, key=lambda p: (p["prompt_id"], p["chosen"]["candidate_idx"],
                                            p["rejected"]["candidate_idx"]))
    kept_seq = seq_sorted[:max_seq]
    info = {"limit": cap, "pre_cap_templated_seq": len(seq),
            "post_cap_templated_seq": len(kept_seq), "dropped": len(seq) - len(kept_seq),
            "max_templated_seq_allowed": max_seq, "applied": len(kept_seq) < len(seq)}
    return orig + kept_seq, info


# --- report ------------------------------------------------------------------

def _report(pairs, cap_info, dropped_no_signal, guard, seed, fixture) -> dict:
    per_source, per_family, rung_hist, pp_dist = {}, {}, {}, {}
    kinds = {"adjacent": 0, "distant": 0, "same_rung": 0}
    no_pass = 0
    per_prompt = {}
    for p in pairs:
        per_source[p["source"]] = per_source.get(p["source"], 0) + 1
        per_family[p["family"]] = per_family.get(p["family"], 0) + 1
        key = f"{p['chosen']['rung']}->{p['rejected']['rung']}"
        rung_hist[key] = rung_hist.get(key, 0) + 1
        kinds[p["kind"]] += 1
        if not p["prompt_has_pass"]:
            no_pass += 1
        per_prompt[p["prompt_id"]] = per_prompt.get(p["prompt_id"], 0) + 1
    for cnt in per_prompt.values():
        pp_dist[str(cnt)] = pp_dist.get(str(cnt), 0) + 1
    n = len(pairs)
    adj_dist_total = kinds["adjacent"] + kinds["distant"]
    return {
        "seed": seed, "fixture": fixture, "pair_count": n,
        "per_source": dict(sorted(per_source.items())),
        "templated_seq_share": round(per_source.get("templated_seq", 0) / n, 4) if n else 0.0,
        "templated_seq_cap": cap_info,
        "per_family": dict(sorted(per_family.items())),
        "rung_transition_histogram": dict(sorted(rung_hist.items())),
        "adjacent_vs_distant": {
            **kinds,
            "adjacent_share": round(kinds["adjacent"] / adj_dist_total, 4) if adj_dist_total else 0.0,
        },
        "pairs_from_no_pass_prompts": no_pass,
        "pairs_from_no_pass_note": "pairs whose prompt had NO candidate reach tests_passed — "
        "preference learns from partial progress where SFT required a full correct trace.",
        "per_prompt_pair_distribution": dict(sorted(pp_dist.items(), key=lambda kv: int(kv[0]))),
        "prompts_dropped_no_signal": dropped_no_signal,
        "overlap_guard": guard,
    }


# --- driver ------------------------------------------------------------------

def build(candidates_path, out_path=None, *, seed=SEED, verify=True, timeout_s=10.0) -> dict:
    # Ingest gate (R3-2a): refuse malformed candidates before anything consumes them. Structural
    # only — coverage/--strict stays operator-run so the small pre-graded fixtures still pass.
    guard = _structural(candidates_path)
    if not guard.ok:
        raise SystemExit(f"candidate validation failed: {guard.errors[0]}")
    cands = poolmod._read_jsonl(candidates_path)
    fixture = str(candidates_path) == str(FIXTURE_CANDS)
    _ensure_signals(cands, verify=verify, timeout_s=timeout_s)

    by_prompt: dict = {}
    for c in cands:
        by_prompt.setdefault(c["prompt_id"], []).append(c)

    pairs, dropped_no_signal = [], 0
    for pid in sorted(by_prompt):
        pp = _pairs_for_prompt(by_prompt[pid])
        if not pp:
            dropped_no_signal += 1
        pairs += pp
    pairs, cap_info = _apply_seq_cap(pairs)

    # deterministic global ordering => byte-identical rebuild
    pairs.sort(key=lambda p: (p["prompt_id"], p["chosen"]["candidate_idx"],
                              p["rejected"]["candidate_idx"]))

    # overlap guard on the prompts actually used (join back to the resolved pool)
    pool_by_id = {p["task_id"]: p for p in poolmod.resolve_pool()}
    used = [pool_by_id[pid] for pid in sorted(by_prompt) if pid in pool_by_id]
    guard = poolmod.overlap_guard(used) if used else {"ok": True, "note": "no pooled prompts"}

    report = _report(pairs, cap_info, dropped_no_signal, guard, seed, fixture)
    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, sort_keys=True) + "\n")
        out_path.with_suffix(".report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"pairs={report['pair_count']} per_source={report['per_source']} "
          f"seq_share={report['templated_seq_share']:.2%} "
          f"adjacent={report['adjacent_vs_distant']['adjacent']} "
          f"distant={report['adjacent_vs_distant']['distant']} "
          f"no_pass_prompt_pairs={report['pairs_from_no_pass_prompts']} "
          f"dropped_no_signal={dropped_no_signal} guard_ok={guard.get('ok')}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build R3 verifier-graded preference pairs")
    ap.add_argument("--candidates", default=str(FIXTURE_CANDS),
                    help="graded/raw candidates jsonl (default: the committed fixtures)")
    ap.add_argument("--out", default=str(ROOT / "sft/data/r3_pairs.jsonl"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-verify", action="store_true",
                    help="fail instead of grading candidates that lack `signals`")
    ap.add_argument("--timeout", type=float, default=10.0)
    args = ap.parse_args(argv)
    build(args.candidates, args.out, seed=args.seed, verify=not args.no_verify,
          timeout_s=args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
