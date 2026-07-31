"""Kaggle dual-T4 entrypoint for RTLForge R3 CANDIDATE GENERATION. Human-triggered.

NO TRAINING happens here. R3 initializes from BASE (Qwen/Qwen2.5-Coder-7B-Instruct); the
R2f adapter is a retained NEGATIVE-result artifact and is NOT loaded. This kernel does two
things and emits exactly two outputs: (1) SAMPLED candidate completions for the R3 pool,
and (2) a $0 base-model per-corpus loss piggyback (forward passes only).

CRITICAL DECODING DISTINCTION (read this before touching any decode knob):
  * CANDIDATE GENERATION is SAMPLED — R3_SAMPLING_DECODE below: k=8 per prompt, temperature
    0.8, top_p 0.95, base seed 20260729, and a DISTINCT per-candidate seed (20260729 +
    candidate_idx) recorded on every row. Sampling is what makes candidates DIFFER so the
    verifier can rank them into preference pairs.
  * This is NOT the eval decode config. The R1c EVAL decode (R3_EVAL_DECODE == the frozen
    greedy do_sample=False, gen_max_new_tokens=1024 that produced the 0.381 baseline) is
    UNTOUCHED by this unit. Nothing in this kernel evaluates public/held/probe or reads the
    sampling config for grading. The eval path stays byte-identical to R1c
    (asserted by sft.eval.grade_r2f.assert_decode_parity + tests/test_r3_decode_separation.py).

FAIL-FAST PREFLIGHT: reuses sft.kaggle.kernel_r2f._preflight VERBATIM (hash-pinned payload
check, exactly-one-dataset glob, STALE DATASET message) — run FIRST, before any pip/network/
torch, in both smoke and full paths. The R3 pool file (r3_prompt_pool.jsonl) was added to the
shared payload_manifest.json (not a fork). Module top-level is import-safe (no torch/GPU) so
host tests can import it.

BASE-LOSS PIGGYBACK (the deferred $0 measurement from R2-CLOSE gap ii): compute the base
model's mean token-level loss on the 40-item sample of the 501 ORIGINALS vs the 270
templated SEQUENTIAL answers (the pool references, tagged by `source`). If base loss is
already low on the templated sequential answers, that directly explains R2f's 0.137 opening
loss as a low-entropy-corpus effect, not new capability. Emitted between stdout sentinels
=== BASELOSS_BEGIN === / === BASELOSS_END ===.
"""
# ---- RUN MODE (line rewritten by build_and_push.sh — do not reformat) ----
SMOKE = False   # SMOKE_FLAG_LINE
import json  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

# REUSE the R2f-2b payload machinery verbatim (do NOT reimplement it).
from sft.kaggle.kernel_r2f import (  # noqa: E402
    WORKING, _dump_pip_freeze, _hw_check, _pip_install_lock, _preflight,
)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
SMOKE = os.environ.get("SMOKE", "1" if SMOKE else "0") not in ("", "0", "false", "False")

BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"   # R3 inits from BASE, not the R2f adapter
SAMPLING_SEED = 20260729
K = 8                                            # candidates sampled per prompt
GEN_MAX_NEW_TOKENS = 1024

# --- the two NAMED, DISTINCT decode configs (kept apart on purpose) -----------
# Candidate generation: SAMPLED. This config is READ ONLY by the generation path.
R3_SAMPLING_DECODE = {
    "do_sample": True, "temperature": 0.8, "top_p": 0.95,
    "num_candidates": K, "base_seed": SAMPLING_SEED, "gen_max_new_tokens": GEN_MAX_NEW_TOKENS,
}
# Eval decode: the FROZEN R1c greedy config (do_sample=False). Recorded here for provenance;
# this kernel never evaluates, so it is never used to decode — it documents what stays fixed.
R3_EVAL_DECODE = {"do_sample": False, "gen_max_new_tokens": 1024}

BASELOSS_BEGIN = "=== BASELOSS_BEGIN ==="
BASELOSS_END = "=== BASELOSS_END ==="
BASELOSS_N_ORIGINALS = 40   # fixed 40-item sample of the 501 originals

# Kernel identity — printed as the FIRST stdout line (before preflight) and written into the
# manifest, so a wrong-kernel run (e.g. the R2f training kernel, a CLOSED NEGATIVE arm) is
# unmistakable in the log and can never be read as R3 candidate output.
KERNEL_UNIT = "R3-2"
KERNEL_IDENTITY = f"[kernel] unit={KERNEL_UNIT} script=kernel_r3.py"


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _candidate_seed(idx: int) -> int:
    """Per-candidate seed, recorded on every row (reproducible sampling)."""
    return SAMPLING_SEED + idx


def _render(tokenizer, prompt: str) -> str:
    """Format a task prompt with the model's chat template (R1c parity)."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def _load_base(dtype="float16"):
    """Load the BASE model 4-bit on the single visible T4 (no adapter)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, torch_dtype=torch.float16, device_map={"": 0})
    model.eval()
    return model, tok


def _sample_candidates(model, tok, pool, *, limit=None):
    """k=8 SAMPLED completions per pool prompt. Returns candidate rows."""
    import torch
    rows = []
    prompts = pool if limit is None else pool[:limit]
    for p in prompts:
        enc = tok(_render(tok, p["prompt"]), return_tensors="pt").to(model.device)
        for idx in range(K):
            seed = _candidate_seed(idx)
            torch.manual_seed(seed)
            out = model.generate(
                **enc, do_sample=True, temperature=R3_SAMPLING_DECODE["temperature"],
                top_p=R3_SAMPLING_DECODE["top_p"], max_new_tokens=GEN_MAX_NEW_TOKENS,
                pad_token_id=tok.eos_token_id)
            text = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            rows.append({"prompt_id": p["task_id"], "candidate_idx": idx,
                         "seed": seed, "completion": text})
    return rows


def _mean_token_loss(model, tok, texts) -> dict:
    """Mean per-token cross-entropy of the BASE model over each reference text (forward
    pass, teacher-forced). Averaged across texts; low loss => low-entropy corpus."""
    import torch
    losses = []
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=2048).input_ids.to(model.device)
            if ids.shape[1] < 2:
                continue
            out = model(ids, labels=ids)
            losses.append(float(out.loss))
    mean = sum(losses) / len(losses) if losses else None
    return {"n": len(losses), "mean_token_loss": mean}


def _base_loss_piggyback(model, tok, pool):
    """Base loss on 40 originals vs the 270 templated sequential answers (pool references)."""
    import random
    orig = [p for p in pool if p["source"] == "original" and p.get("reference")]
    seq = [p for p in pool if p["source"] == "templated_seq" and p.get("reference")]
    rng = random.Random(SAMPLING_SEED)
    orig_sample = rng.sample(orig, min(BASELOSS_N_ORIGINALS, len(orig)))
    block = {
        "note": "base-model mean token-level loss (forward passes only, NO training). Low "
                "loss on the templated sequential answers => R2f's 0.137 opening loss is a "
                "low-entropy-corpus effect, not new capability.",
        "originals": _mean_token_loss(model, tok, [p["reference"] for p in orig_sample]),
        "templated_sequential": _mean_token_loss(model, tok, [p["reference"] for p in seq]),
    }
    print(BASELOSS_BEGIN, flush=True)
    print(json.dumps(block), flush=True)
    print(BASELOSS_END, flush=True)
    return block


def main():
    print(KERNEL_IDENTITY, flush=True)   # FIRST stdout line, before preflight — identity sentinel
    print(f"[mode] SMOKE={SMOKE}", flush=True)
    # PREFLIGHT FIRST (reused verbatim) — hash-pinned payload before any pip/network/torch.
    DATASET, _pf = _preflight()
    _hw_check()
    _pip_install_lock(DATASET)
    print("[pip] lock install done", flush=True)

    import torch
    sys.path.insert(0, DATASET)
    assert torch.cuda.is_available(), "no CUDA — Kaggle GPU accelerator not enabled"

    pool = _read_jsonl(f"{DATASET}/r3_prompt_pool.jsonl")
    model, tok = _load_base()

    if SMOKE:
        rows = _sample_candidates(model, tok, pool, limit=2)
        assert rows and all(r["completion"] is not None for r in rows), "smoke candidates empty"
        _base_loss_piggyback(model, tok, pool[:4])
        _dump_pip_freeze()
        print(f"R3 SMOKE done: {len(rows)} candidates (2 prompts x k={K})")
        return

    rows = _sample_candidates(model, tok, pool)
    os.makedirs(WORKING, exist_ok=True)
    with open(f"{WORKING}/r3_candidates.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[candidates] wrote {len(rows)} rows ({len(pool)} prompts x k={K})", flush=True)

    _base_loss_piggyback(model, tok, pool)   # the only other output: the BASELOSS block

    manifest = {"unit": KERNEL_UNIT, "base_model": BASE_MODEL, "k": K,
                "sampling_decode": R3_SAMPLING_DECODE, "eval_decode_untouched": R3_EVAL_DECODE,
                "n_prompts": len(pool), "n_candidates": len(rows), "no_training": True,
                "r2f_adapter_excluded": True}
    pathlib.Path(f"{WORKING}/r3_manifest.json").write_text(json.dumps(manifest, indent=2))
    _dump_pip_freeze()
    print("R3 kernel done: r3_candidates.jsonl + BASELOSS block written (no training)")


if __name__ == "__main__":
    main()
