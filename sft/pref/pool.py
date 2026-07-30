"""R3 STEP 1 — resolve the candidate-sampling prompt pool and gate it.

Grounding enters R3 as PREFERENCE, not imitation, so R3 needs prompts to SAMPLE the
BASE model on (k=8, sampled; see sft/kaggle/kernel_r3.py) and then VERIFY. Two sources,
each tagged `source`:

  original      : the 80-task held-in TRAIN split (eval/tasks/train.jsonl) the R2d
                  501-example SFT corpus was rejection-sampled from (71/80 distinct tasks
                  yielded >=1 verifier-passing trace; all 80 carry a testbench and are
                  DISJOINT from public/held). These are the untemplated originals.
  templated_seq : the programmatic sequential goldens (sft/data/r2f_seq_pool.jsonl, 300),
                  MINUS the 30 held-out probe tasks (sft/data/r2f_probe.jsonl) => 270.
                  Reusable, but CAPPED downstream (build_pairs enforces <=35% of final
                  pairs) so R3 cannot become R2f-by-another-route.

Gate (the R2a-R2d overlap guard, eval.contamination 8-gram + exact-dup): every pool
prompt is checked against BOTH eval splits (public + held). An exact task-level duplicate
(whitespace-normalized prompt+reference equality — the SAME rule R2f-2 locked, not the
identifier-normalized rtl_hash that false-positives on trivial gates) is a HARD FAIL; the
max/mean 8-gram overlap ratio per split is reported (zero-exact-hit expectation).

CLI:
  python -m sft.pref.pool --out sft/data/r3_prompt_pool.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.contamination import _ngrams  # the genuine R2a-R2d 8-gram primitive

ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN_ORIGINALS = ROOT / "eval/tasks/train.jsonl"
SEQ_POOL = ROOT / "sft/data/r2f_seq_pool.jsonl"
PROBE = ROOT / "sft/data/r2f_probe.jsonl"
PUBLIC = ROOT / "eval/tasks/public.jsonl"
HELD = ROOT / "eval/tasks/held_out.jsonl"

TEMPLATED_SEQ_CAP = 0.35   # <=35% of FINAL pairs (enforced in build_pairs, reported here)


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _norm_ws(text: str) -> str:
    """Whitespace-normalized text for exact-duplicate equality (R2f-2 rule)."""
    return " ".join((text or "").split())


def load_originals() -> list[dict]:
    """The untemplated train split — every task carries a testbench (verifiable) and is
    disjoint from the eval splits."""
    out = []
    for t in _read_jsonl(TRAIN_ORIGINALS):
        out.append({
            "task_id": t["id"], "source": "original",
            "prompt": t["prompt"], "reference": t.get("reference", ""),
            "family": t.get("category", "unknown"),
            "testbench": t["testbench"],   # verify path resolves the TB from here
        })
    return out


def load_templated_seq() -> list[dict]:
    """The programmatic sequential pool MINUS the 30 probe tasks. No testbench stored:
    the verify path rebuilds it in-container via seqgen.design_from_record + build_tb,
    joining back on task_id (see build_pairs._resolve_testbench)."""
    probe_ids = {r["id"] for r in _read_jsonl(PROBE)}
    out = []
    for r in _read_jsonl(SEQ_POOL):
        if r["task_id"] in probe_ids:
            continue   # never sample the memorization-diagnostic holdout
        out.append({
            "task_id": r["task_id"], "source": "templated_seq",
            "prompt": r["prompt"], "reference": r.get("completion", ""),
            "family": r.get("family", "unknown"),
            "template_id": r.get("template_id"),
        })
    return out


def resolve_pool() -> list[dict]:
    return load_originals() + load_templated_seq()


def _problem_text(p: dict) -> str:
    return f"{p['prompt']}\n{p['reference']}"


def overlap_guard(pool: list[dict]) -> dict:
    """R2a-R2d guard against BOTH eval splits. Exact whitespace-normalized duplicates are
    a HARD FAIL; 8-gram max/mean per split are reported. Returns the report; raises
    RuntimeError on any exact task-level duplicate."""
    report = {"n_pool": len(pool), "splits": {}, "exact_duplicates": []}
    for name, path in (("public", PUBLIC), ("held", HELD)):
        eval_probs = _read_jsonl(path)
        eval_norm = {_norm_ws(_problem_text(e)) for e in eval_probs}
        eval_grams: set = set()
        for e in eval_probs:
            eval_grams |= _ngrams(_problem_text(e))
        ratios = []
        for p in pool:
            if _norm_ws(_problem_text(p)) in eval_norm:
                report["exact_duplicates"].append({"task_id": p["task_id"], "split": name})
            grams = _ngrams(_problem_text(p))
            ratios.append(len(grams & eval_grams) / len(grams) if grams else 0.0)
        report["splits"][name] = {
            "max_overlap": round(max(ratios), 4) if ratios else 0.0,
            "mean_overlap": round(sum(ratios) / len(ratios), 4) if ratios else 0.0,
        }
    report["exact_duplicate_count"] = len(report["exact_duplicates"])
    report["ok"] = report["exact_duplicate_count"] == 0
    if not report["ok"]:
        raise RuntimeError(
            f"OVERLAP GUARD HARD FAIL: {report['exact_duplicate_count']} exact task-level "
            f"duplicate(s) of an eval prompt in the R3 pool: {report['exact_duplicates']}. "
            "A sampling prompt that equals an eval prompt is leakage — remove it.")
    return report


def build(out_path=None) -> dict:
    pool = resolve_pool()
    guard = overlap_guard(pool)   # raises on exact dup
    n_orig = sum(1 for p in pool if p["source"] == "original")
    n_seq = sum(1 for p in pool if p["source"] == "templated_seq")
    report = {
        "note": "R3 candidate-sampling prompt pool. source in {original, templated_seq}.",
        "originals_drawn_from": "eval/tasks/train.jsonl (80-task held-in train split); the "
                                "R2d 501-example SFT corpus was rejection-sampled from it "
                                "(71/80 distinct tasks yielded >=1 verifier-passing trace).",
        "counts": {"total": len(pool), "original": n_orig, "templated_seq": n_seq},
        "templated_seq_share_of_pool": round(n_seq / len(pool), 4) if pool else 0.0,
        "templated_seq_pair_cap": TEMPLATED_SEQ_CAP,
        "overlap_guard": guard,
    }
    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for p in pool:
                f.write(json.dumps(p, sort_keys=True) + "\n")
        out_path.with_suffix(".report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"pool: total={len(pool)} original={n_orig} templated_seq={n_seq} "
          f"(seq share {report['templated_seq_share_of_pool']:.2%}); overlap guard "
          f"exact_dups={guard['exact_duplicate_count']} ok={guard['ok']}; "
          f"8-gram max public={guard['splits']['public']['max_overlap']} "
          f"held={guard['splits']['held']['max_overlap']}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Resolve + gate the R3 candidate-sampling pool")
    ap.add_argument("--out", default=str(ROOT / "sft/data/r3_prompt_pool.jsonl"))
    args = ap.parse_args(argv)
    build(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
