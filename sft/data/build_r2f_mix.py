"""R2f-2 corpus mix: reserve an in-distribution PROBE, then merge the programmatic
sequential pool into the R2 corpus as train_r2f.jsonl.

PROBE PURPOSE (the reportable finding this file exists to enable):
  The real eval (public/held) is UNTEMPLATED. The probe is 30 items drawn from the
  SAME parameterized templates the model trains on. If, after R2f training, the
  probe pass@1 jumps sharply while the real public eval does not move, we have
  measured TEMPLATE MEMORIZATION, not new capability. That is a result worth
  reporting, not a failure to hide — r2f_verdict emits the probe-vs-public delta as
  a first-class diagnostic. The probe is NEVER trained on (it is subtracted from the
  270 sequential items that enter the mix).

Deterministic + idempotent: given --seed, every output is byte-identical on re-run
(sorted-key JSON, seeded probe pick, seeded shuffle). Reuses the R2a-R2d guard
primitives and the seqgen provenance rebuild — nothing here is reinvented.

CLI:
  python -m sft.data.build_r2f_mix --seed 20260729
  python -m sft.data.build_r2f_mix --seed 20260729 --out /tmp/mix2.jsonl  # idempotency check
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from eval.contamination import _ngrams  # the genuine R2a-R2d 8-gram primitive
from sft.gen.seqgen import (
    _load_eval,
    _rtl_tokens,
    design_from_record,
    dump_jsonl,
    rtl_hash,
    spec_fp,
)

ROOT = Path(__file__).resolve().parent.parent.parent
POOL = ROOT / "sft/data/r2f_seq_pool.jsonl"          # 300 programmatic verified items
ORIG = ROOT / "sft/data/train.jsonl"                 # 501 R2 corpus items
PUBLIC = ROOT / "eval/tasks/public.jsonl"
HELDOUT = ROOT / "eval/tasks/held_out.jsonl"

PROBE_OUT = ROOT / "sft/data/r2f_probe.jsonl"
TRAIN_OUT = ROOT / "sft/data/train_r2f.jsonl"
REPORT_OUT = ROOT / "sft/data/train_r2f.report.json"

DEFAULT_SEED = 20260729
# Stratified probe: 10% of each family, spread across template_ids. Sums to 30.
PROBE_PER_FAMILY = {"fsm": 14, "edge": 7, "counters": 5, "shift": 4}


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _raw(text: str) -> str:
    """Whitespace-normalized, lowercased text — the basis for EXACT task-level
    duplicate detection (no identifier renaming, so two structurally-identical but
    differently-named trivial gates are correctly NOT duplicates)."""
    import re
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _ptext(prompt: str, rtl: str) -> str:
    return f"{prompt}\n{rtl}"


def r2_schema() -> tuple:
    """The R2 train.jsonl flat schema, read from the REAL file (never hardcoded)."""
    first = _read_jsonl(ORIG)[0]
    return tuple(sorted(first.keys()))


def pick_probe(pool: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Reserve PROBE_PER_FAMILY items per family, spread across template_ids.

    Deterministic: within a family, items are shuffled by a family-seeded RNG, then
    picked round-robin across sorted template_ids so every template contributes as
    evenly as possible. Returns (probe_records, remaining_records) partitioning pool.
    """
    probe_ids: set[str] = set()
    for fam, n in PROBE_PER_FAMILY.items():
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in pool:
            if r["family"] == fam:
                groups[r["template_id"]].append(r)
        rng = random.Random(f"{seed}:{fam}")
        for tid in groups:
            groups[tid].sort(key=lambda r: r["task_id"])
            rng.shuffle(groups[tid])
        tids = sorted(groups)
        picked: list[str] = []
        i = 0
        while len(picked) < n:
            g = groups[tids[i % len(tids)]]
            if g:
                picked.append(g.pop()["task_id"])
            i += 1
            if i > 10_000:  # ponytail: pool >> n by construction; guard runaway only
                raise RuntimeError(f"probe pick stuck for family {fam}")
        probe_ids.update(picked)
    probe = [r for r in pool if r["task_id"] in probe_ids]
    remaining = [r for r in pool if r["task_id"] not in probe_ids]
    return probe, remaining


def probe_record(rec: dict) -> dict:
    """Pool record -> gradeable eval-task record (same shape grade_problem needs).

    testbench is rebuilt deterministically from provenance (byte-identical to what
    seqgen verified); reference is the already-admitted golden completion.
    """
    design = design_from_record(rec)
    return {
        "id": rec["task_id"],
        "dut_top": rec["task_id"],
        "prompt": rec["prompt"],
        "reference": rec["completion"],
        "testbench": design.testbench,
        "family": rec["family"],
        "template_id": rec["template_id"],
        "params": rec["params"],
        "seed": rec["seed"],
    }


def _tok_stats(records: list[dict]) -> dict:
    tok = sorted(len(_rtl_tokens(r["completion"])) for r in records)
    if not tok:
        return {"n": 0}
    return {
        "n": len(tok),
        "min": tok[0],
        "max": tok[-1],
        "mean": round(sum(tok) / len(tok), 2),
        "median": statistics.median(tok),
    }


def build(seed: int, out_path: Path) -> dict:
    schema = r2_schema()
    pool = _read_jsonl(POOL)
    orig = _read_jsonl(ORIG)

    # --- STEP 1: probe holdout ------------------------------------------------
    probe, remaining = pick_probe(pool, seed)

    # --- STEP 2: project remaining seq items to the exact R2 schema ----------
    seq_r2 = [{k: r[k] for k in schema} for r in remaining]
    for r in seq_r2:
        assert tuple(sorted(r.keys())) == schema, "seq projection drifted from R2 schema"

    # cross-corpus dedupe: normalized-RTL hash + spec fingerprint vs the 501 originals
    orig_rtl = {rtl_hash(r["completion"]) for r in orig}
    orig_spec = {spec_fp(r["prompt"]) for r in orig}
    kept, dropped = [], []
    for r in seq_r2:
        if rtl_hash(r["completion"]) in orig_rtl or spec_fp(r["prompt"]) in orig_spec:
            dropped.append(r["task_id"])
        else:
            kept.append(r)

    merged = orig + kept
    for r in merged:  # schema is uniform across BOTH corpora
        assert tuple(sorted(r.keys())) == schema, f"schema drift in {r.get('task_id')}"

    # --- re-run the R2a-R2d overlap guard on the FINAL merged file -----------
    # The genuine R2a-R2d guard (eval.contamination) is an 8-gram OVERLAP-RATIO
    # measurement; the hard FAIL is an EXACT task-level duplicate of an eval
    # problem (same id, or raw-identical spec/RTL). Identifier-normalized hashing
    # is deliberately NOT the dup gate — it false-positives on trivial gates that
    # legitimately exist as DISTINCT tasks in both corpora (train `nor2` vs eval
    # `norgate`: same boolean function, different module/ports, not leakage).
    pub, held = _load_eval(PUBLIC), _load_eval(HELDOUT)
    eval_ids = {p["id"] for p in pub} | {p["id"] for p in held}
    eval_prompt = {_raw(p["prompt"]) for p in pub + held}
    eval_ref = {_raw(p["reference"]) for p in pub + held}
    pub_grams: set = set().union(*(_ngrams(_ptext(p["prompt"], p["reference"])) for p in pub))
    held_grams: set = set().union(*(_ngrams(_ptext(p["prompt"], p["reference"])) for p in held))

    def _ratio(grams: set, ref: set) -> float:
        return len(grams & ref) / len(grams) if grams else 0.0

    hard_hits, pub_sims, held_sims = [], [], []
    for r in merged:
        if (r["task_id"] in eval_ids or _raw(r["prompt"]) in eval_prompt
                or _raw(r["completion"]) in eval_ref):
            hard_hits.append(r["task_id"])
        g = _ngrams(_ptext(r["prompt"], r["completion"]))
        pub_sims.append(_ratio(g, pub_grams))
        held_sims.append(_ratio(g, held_grams))
    assert not hard_hits, f"OVERLAP GUARD: exact eval duplicates in merged corpus: {hard_hits}"

    # --- deterministic shuffle + write ---------------------------------------
    random.Random(seed).shuffle(merged)
    out_path.write_text(dump_jsonl(merged), encoding="utf-8", newline="\n")
    PROBE_OUT.write_text(dump_jsonl([probe_record(r) for r in probe]),
                         encoding="utf-8", newline="\n")

    def _mm(xs):
        return {"max": round(max(xs), 4), "mean": round(sum(xs) / len(xs), 4)}

    report = {
        "seed": seed,
        "counts": {
            "original": len(orig),
            "pool": len(pool),
            "probe": len(probe),
            "sequential_into_mix": len(kept),
            "merged_total": len(merged),
        },
        "by_source": dict(sorted(Counter(r["source"] for r in merged).items())),
        "by_category": dict(sorted(Counter(r["category"] for r in merged).items())),
        "probe": {
            "purpose": "in-distribution templated holdout; sharp probe gain without "
                       "real-eval movement = template memorization, a reportable finding",
            "per_family": dict(sorted(Counter(r["family"] for r in probe).items())),
            "distinct_template_ids": len({r["template_id"] for r in probe}),
        },
        "dedupe": {
            "method": "normalized-RTL sha256 + whitespace-normalized spec fingerprint vs 501 originals",
            "dropped_count": len(dropped),
            "dropped_ids": sorted(dropped),
        },
        "overlap_vs_eval": {
            "hard_dup_hits": len(hard_hits),
            "public": _mm(pub_sims),
            "held_out": _mm(held_sims),
        },
        "token_length": {
            "merged": _tok_stats(merged),
            "original_only": _tok_stats(orig),
            "sequential_into_mix": _tok_stats(kept),
        },
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                          encoding="utf-8", newline="\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build R2f probe + merged train_r2f.jsonl")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", default=str(TRAIN_OUT), help="merged corpus path")
    args = ap.parse_args(argv)
    rep = build(args.seed, Path(args.out))
    c = rep["counts"]
    print(f"merged={c['merged_total']} (orig={c['original']} + seq={c['sequential_into_mix']}) "
          f"probe={c['probe']} dropped={rep['dedupe']['dropped_count']} "
          f"hard_dup={rep['overlap_vs_eval']['hard_dup_hits']}")
    print(f"by_source={rep['by_source']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
