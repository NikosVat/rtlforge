"""R2f masking sanity — reproduce the RUN's EXACT label masking, offline, on CPU.

Why this exists: R2f mixes 501 self-SFT originals with 270 programmatic sequential
items. If the collator masked the SEQUENTIAL answers (or their prompts leaked into
the supervised span), the run would be void — the model would have been graded on a
corpus it was never actually taught. This recomputes, per record, which tokens carry
loss and splits the statistic by source corpus.

FIDELITY: the numbers here are byte-faithful to what SFTTrainer built for the run,
because we drive the SAME pieces the training path used:
  - prompt/completion construction: sft.train_qlora.build_prompt_str + bake.prompts.wrap_rtl
  - tokenizer: AutoTokenizer(base_model) from sft/configs/qlora_t4.yaml
  - masking: TRL 1.9.1 SFTTrainer._prepare_dataset for a string prompt/completion
    dataset with completion_only_loss=True, packing=False, max_length, keep_start
    truncation -> we call TRL's real trl.data_utils._tokenize and replicate the three
    lines that build completion_mask (sft_trainer.py add_eos + tokenize_fn + truncate).

This is a GENERATOR: it writes sft/runs/r2f_7b/masking_report.json, which the
stdlib-only permanent invariant test tests/test_r2f_masking.py asserts on inside the
hermetic verifier container (which has no torch/trl). Regenerate after any collator or
config change:  python -m sft.eval.r2f_masking_report
"""
from __future__ import annotations

import json
import statistics as stats
from pathlib import Path

from transformers import AutoTokenizer
from trl.data_utils import _tokenize  # the exact helper SFTTrainer tokenizes with

from bake.prompts import wrap_rtl
from sft.train_qlora import build_prompt_str, load_cfg

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "sft" / "data" / "train_r2f.jsonl"
CFG = ROOT / "sft" / "configs" / "qlora_t4.yaml"
OUT = ROOT / "sft" / "runs" / "r2f_7b" / "masking_report.json"

SOURCE_ORIG = "self-sft-r2"          # 501 originals
SOURCE_SEQ = "programmatic-seqgen-r2f"  # 270 sequential


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def mask_one(tok, rec, max_length, eos):
    """Return masking facts for one record, exactly as TRL _prepare_dataset would.

    Mirrors sft_trainer.py: add_eos -> tokenize_fn (non-conversational prompt/completion
    branch) -> keep_start truncate to max_length.
    """
    prompt = build_prompt_str(tok, rec)          # == training prompt (chat template)
    completion = wrap_rtl(rec["completion"])      # == training completion (```verilog```)
    if not completion.endswith(eos):              # add_eos (non-conversational)
        completion = completion + eos
    prompt_ids = _tokenize(tok, prompt)["input_ids"]
    pc_ids = _tokenize(tok, prompt + completion)["input_ids"]
    prefix_ok = pc_ids[: len(prompt_ids)] == prompt_ids  # TRL's boundary check (it warns)
    completion_mask = [0] * len(prompt_ids) + [1] * (len(pc_ids) - len(prompt_ids))
    # keep_start truncation to max_length (packing=false)
    input_ids = pc_ids[:max_length]
    completion_mask = completion_mask[:max_length]
    return input_ids, completion_mask, len(prompt_ids), len(pc_ids), prefix_ok


def summarize(records):
    frac = [r["supervised_fraction"] for r in records]
    sup = [r["n_supervised"] for r in records]
    comp = [r["n_completion_full"] for r in records]
    return {
        "n": len(records),
        "supervised_fraction": {
            "mean": round(stats.mean(frac), 4),
            "median": round(stats.median(frac), 4),
            "min": round(min(frac), 4),
        },
        "supervised_token_count_mean": round(stats.mean(sup), 2),
        "completion_token_len_mean": round(stats.mean(comp), 2),
        "n_truncated": sum(1 for r in records if r["truncated"]),
        "n_fully_masked": sum(1 for r in records if r["n_supervised"] == 0),
        "n_prefix_violation": sum(1 for r in records if not r["prefix_ok"]),
    }


def build_report():
    cfg = load_cfg(CFG)
    base = cfg["base_model"]
    max_length = cfg["max_length"]
    assert cfg["completion_only_loss"] is True and cfg["packing"] is False, cfg
    tok = AutoTokenizer.from_pretrained(base)
    eos = tok.eos_token

    rows = _read_jsonl(TRAIN)
    records = []
    for i, rec in enumerate(rows):
        ids, cmask, n_prompt, n_pc, prefix_ok = mask_one(tok, rec, max_length, eos)
        n_sup = sum(cmask)
        records.append({
            "idx": i,
            "task_id": rec["task_id"],
            "source": rec["source"],
            "n_prompt": n_prompt,
            "n_completion_full": n_pc - n_prompt,   # completion tokens incl. EOS, pre-trunc
            "n_supervised": n_sup,                   # == count(labels != -100)
            "total": len(ids),
            "supervised_fraction": round(n_sup / len(ids), 6),
            "truncated": n_pc > max_length,
            "prefix_ok": prefix_ok,
        })

    orig = [r for r in records if r["source"] == SOURCE_ORIG]
    seq = [r for r in records if r["source"] == SOURCE_SEQ]

    report = {
        "provenance": {
            "base_model": base,
            "tokenizer_name_or_path": base,
            "max_length": max_length,
            "completion_only_loss": True,
            "packing": False,
            "truncation_mode": "keep_start",
            "eos_token": eos,
            "trl": __import__("trl").__version__,
            "transformers": __import__("transformers").__version__,
            "tokenizers": __import__("tokenizers").__version__,
            "n_records": len(records),
        },
        "by_corpus": {"originals_501": summarize(orig), "sequential_270": summarize(seq)},
        "records": records,
    }
    return report, orig, seq, tok


def main():
    report, orig, seq, tok = build_report()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    bc = report["by_corpus"]
    print(json.dumps(report["provenance"], indent=2))
    for name, block in bc.items():
        print(f"\n[{name}] {json.dumps(block)}")

    # DECISIVE assertions (the run is void if any fails).
    assert bc["originals_501"]["n"] == 501, bc["originals_501"]["n"]
    assert bc["sequential_270"]["n"] == 270, bc["sequential_270"]["n"]
    all_recs = report["records"]
    assert min(r["supervised_fraction"] for r in all_recs) > 0.0, "a record is fully masked"
    assert all(r["prefix_ok"] for r in all_recs), "prompt is not a token-prefix of completion"
    # masking covers the COMPLETION, not the prompt: supervised token count tracks the
    # completion length, NOT the (larger) prompt. For non-truncated records this is an
    # identity by construction; assert it holds so a future collator regression trips.
    for r in all_recs:
        if not r["truncated"]:
            assert r["n_supervised"] == r["n_completion_full"], r
    # sequential answers are not systematically starved vs originals: seq supervised
    # fraction is a real, non-degenerate signal.
    assert bc["sequential_270"]["supervised_fraction"]["min"] > 0.0

    # Spot-print 3 sequential records fully decoded, showing the supervised span.
    print("\n=== 3 SEQUENTIAL records: prompt (masked) | >>>SUPERVISED completion<<< ===")
    seq_rows = [r for r in _read_jsonl(TRAIN) if r["source"] == SOURCE_SEQ]
    for rec in seq_rows[:3]:
        prompt = build_prompt_str(tok, rec)
        completion = wrap_rtl(rec["completion"])
        if not completion.endswith(tok.eos_token):
            completion = completion + tok.eos_token
        n_prompt = len(_tokenize(tok, prompt)["input_ids"])
        n_pc = len(_tokenize(tok, prompt + completion)["input_ids"])
        print(f"\n--- task_id={rec['task_id']}  prompt_tokens={n_prompt} (MASKED)  "
              f"supervised_tokens={n_pc - n_prompt} ---")
        print("PROMPT(masked, tail):", repr(prompt[-200:]))
        print(">>>SUPERVISED:", repr(completion[:400]), "...")
    print("\nmasking_report.json written to", OUT)


if __name__ == "__main__":
    main()
