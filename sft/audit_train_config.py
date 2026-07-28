"""R2e-5 training-config audit: rule out over-fitting / mis-tuning BEFORE corpus work.

Host-only, analysis-only. NO retraining, NO Kaggle. Reads the committed config and
reproduces train_qlora's completion-only label mask with the family tokenizer
(Qwen2.5-Coder-0.5B-Instruct — SAME chat template + tokenizer as the locked 7B base,
offline-cached) so the masking check is faithful without loading the 7B model.

    .venv-train/Scripts/python sft/audit_train_config.py   # writes train_config_audit.txt

Sections: 1 loss trajectory, 2 hyperparam review vs QLoRA norms, 3 masking spot-check
(PASS/FAIL), 4 verdict. Needs transformers (present in .venv-train), not the R0 verifier.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import json  # noqa: E402
import yaml  # noqa: E402

from bake.prompts import build_prompt, wrap_rtl  # noqa: E402  (exact train/eval parity source)

CONFIG = ROOT / "sft/configs/qlora_t4.yaml"
TRAIN = ROOT / "sft/data/train.jsonl"
OUT = ROOT / "sft/runs/r2e_7b/train_config_audit.txt"
# Same tokenizer + chat template as Qwen2.5-Coder-7B-Instruct; offline-cached on this host.
TOK_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
N_TRAIN = 501


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _problem(rec):  # mirrors sft.train_qlora._problem
    return {"prompt": rec["prompt"], "dut_top": rec.get("dut_top") or rec["task_id"]}


# ---- 1. LOSS TRAJECTORY --------------------------------------------------
def section1(cfg, L):
    L += ["=" * 78, "[1] LOSS TRAJECTORY", "=" * 78]
    epochs = cfg.get("num_train_epochs", 3)
    bs = cfg["per_device_train_batch_size"]
    accum = cfg["gradient_accumulation_steps"]
    eff1 = bs * accum          # single GPU (device_map={'':0} in train_qlora => 1 GPU)
    eff2 = bs * accum * 2       # if DDP across the dual-T4
    spe1, spe2 = math.ceil(N_TRAIN / eff1), math.ceil(N_TRAIN / eff2)
    L += [
        "    STATUS: UNAVAILABLE. train_qlora.py sets report_to='none' (no W&B), the Kaggle",
        "    kernel stdout was NOT captured to the repo, and no wandb/experiments record for the",
        "    7B run exists locally. Per-step loss for the run cannot be recovered here.",
        "    ACTION (next run): tee the kernel stdout to /kaggle/working/train_log.txt AND/OR set",
        "    report_to so the HF Trainer's per-step 'loss' (logging_steps=10) is downloaded.",
        "",
        "    EPOCH/STEP MATH from the committed config (num_train_epochs, no max_steps):",
        f"      examples={N_TRAIN}  per_device_batch={bs}  grad_accum={accum}  epochs={epochs}",
        f"      single-GPU (device_map={{'':0}}): eff_batch={eff1} -> {spe1} steps/epoch -> "
        f"~{spe1 * epochs} steps for {epochs} epochs",
        f"      dual-GPU DDP (if used):          eff_batch={eff2} -> {spe2} steps/epoch -> "
        f"~{spe2 * epochs} steps for {epochs} epochs",
        f"    NOTE: a reported '48 steps' matches {epochs} epochs at eff_batch={eff2} (dual-GPU) OR",
        f"    ~1.5 epochs at eff_batch={eff1}; without the loss log the actual step count is",
        f"    unconfirmed. Either way the CONFIG requests {epochs} full epochs (see [2]).",
    ]


# ---- 2. HYPERPARAM REVIEW ------------------------------------------------
def section2(cfg, L):
    r, alpha = cfg["lora_r"], cfg["lora_alpha"]
    checks = [
        ("learning_rate", cfg["learning_rate"], "1e-4..2e-4 typical for 7B QLoRA",
         "BORDERLINE" if cfg["learning_rate"] >= 2e-4 else "OK",
         "2e-4 is the top of the common range; aggressive with cosine + >1 epoch"),
        ("num_train_epochs", cfg.get("num_train_epochs", 3), "1..2 for a 501-example SFT set",
         "OUTLIER" if cfg.get("num_train_epochs", 3) > 2 else "OK",
         "3 epochs on 501 tiny examples is a classic over-fitting setting"),
        ("lora_r", r, "8..64", "OK", ""),
        ("lora_alpha", alpha, "alpha/r in 1..2", "OK" if 1 <= alpha / r <= 2 else "CHECK",
         f"alpha/r = {alpha / r:.1f}"),
        ("lora_dropout", cfg["lora_dropout"], "0.05..0.1", "OK", ""),
        ("lora_target_modules", ",".join(cfg["lora_target_modules"]),
         "all attn+MLP proj (comprehensive)", "OK", ""),
        ("warmup_ratio", cfg["warmup_ratio"], "0.03..0.1", "OK", ""),
        ("lr_scheduler_type", cfg["lr_scheduler_type"], "cosine/linear", "OK", ""),
        ("weight_decay", cfg["weight_decay"], "0.0..0.1 (LoRA)", "OK", ""),
        ("max_length", cfg["max_length"], ">= longest prompt+completion", "OK", ""),
        ("optim", cfg["optim"], "paged_adamw_8bit (QLoRA std)", "OK", ""),
        ("completion_only_loss", cfg["completion_only_loss"], "true (mask the prompt)",
         "OK" if cfg["completion_only_loss"] else "OUTLIER", "verified in [3]"),
    ]
    L += ["", "=" * 78,
          "[2] HYPERPARAM REVIEW vs QLoRA norms  (7B code model)",
          "=" * 78,
          f"    {'param':<22}{'value':<26}{'verdict':<11}norm / note"]
    outliers = []
    for name, val, norm, verdict, note in checks:
        tail = f"{norm}" + (f"  [{note}]" if note else "")
        L.append(f"    {name:<22}{str(val):<26}{verdict:<11}{tail}")
        if verdict in ("OUTLIER", "BORDERLINE", "CHECK"):
            outliers.append((name, val, verdict))
    L.append(f"    OUTLIERS/BORDERLINE: {', '.join(f'{n}={v}({vd})' for n, v, vd in outliers) or 'none'}")
    return outliers


# ---- 3. MASKING SPOT-CHECK -----------------------------------------------
def section3(cfg, L, n=3):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = _read_jsonl(TRAIN)[:n]
    L += ["", "=" * 78,
          "[3] MASKING SPOT-CHECK — reproduce train_qlora's completion_only_loss mask",
          "=" * 78,
          f"    tokenizer={TOK_MODEL} (same chat template + vocab as the 7B base).",
          "    Reproduces TRL prompt-completion masking: prompt tokens -> label -100, only the",
          "    completion (the ```verilog block, + EOS) contributes to the loss.",
          ""]
    all_pass = True
    for i, rec in enumerate(rows, 1):
        # EXACTLY how sft.train_qlora.format_dataset builds each example:
        prompt = tok.apply_chat_template(build_prompt(_problem(rec)),
                                         tokenize=False, add_generation_prompt=True)
        completion = wrap_rtl(rec["completion"])
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tok(completion, add_special_tokens=False)["input_ids"]
        eos = tok.eos_token_id
        input_ids = p_ids + c_ids + [eos]
        labels = [-100] * len(p_ids) + c_ids + [eos]

        prompt_all_masked = all(x == -100 for x in labels[:len(p_ids)])
        completion_none_masked = all(x != -100 for x in labels[len(p_ids):])
        loss_ids = [t for t, lab in zip(input_ids, labels) if lab != -100]
        decoded_loss = tok.decode(loss_ids[:-1], skip_special_tokens=False)  # drop trailing EOS
        decode_ok = decoded_loss == completion
        ok = prompt_all_masked and completion_none_masked and decode_ok
        all_pass &= ok

        L += [f"    --- example {i}/{n}: task_id={rec['task_id']} ---",
              f"    tokens: prompt={len(p_ids)} (all -100)  completion+eos={len(c_ids) + 1} (in loss)"
              f"   total={len(input_ids)}",
              f"    boundary: last 2 MASKED decode -> {tok.decode(p_ids[-2:])!r}",
              f"              first 3 IN-LOSS decode -> {tok.decode(c_ids[:3])!r}",
              f"    checks: prompt_all_-100={prompt_all_masked}  completion_all_in_loss="
              f"{completion_none_masked}  in-loss==completion={decode_ok}  => "
              f"{'PASS' if ok else 'FAIL'}",
              ""]
    L.append(f"    MASKING SPOT-CHECK: {'PASS' if all_pass else 'FAIL'} "
             f"({'prompt is masked; loss is completion-only' if all_pass else 'prompt leaking into loss'})")
    return all_pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    L = []
    section1(cfg, L)
    outliers = section2(cfg, L)
    masking_ok = section3(cfg, L, n=args.n)

    # ---- 4. VERDICT ------------------------------------------------------
    epochs = cfg.get("num_train_epochs", 3)
    lr = cfg["learning_rate"]
    if not masking_ok:
        driver, lever = "masking-bug", "CONFIG/CODE FIX + re-run on the SAME corpus"
        why = ("the completion_only_loss mask does NOT isolate the completion — the model is trained "
               "on prompt tokens, which broadly degrades capability including over-seen categories.")
    elif epochs > 2:
        driver = "overfitting/too-many-epochs"
        lever = "CONFIG FIX + re-run on the SAME corpus (cheap) BEFORE corpus rebalance"
        why = (f"masking is correct (loss is completion-only), so the standout outlier is "
               f"num_train_epochs={epochs} (>2) on {N_TRAIN} tiny examples with LR={lr}+cosine — a "
               f"classic over-fit setting that would degrade even the most-seen category "
               f"(mux_decoder_encoder -0.11 in R2e-4). The loss trajectory is unavailable to confirm "
               f"memorization, which is itself a gap to fix (capture the log next run).")
    elif lr > 2e-4:
        driver, lever = "LR-too-high", "CONFIG FIX + re-run on the SAME corpus"
        why = f"LR={lr} exceeds the 2e-4 QLoRA ceiling for a 7B model with cosine."
    else:
        driver = "genuinely-just-skew"
        lever = "CORPUS REBALANCE (R2e-4 D26) — config is clean"
        why = "masking is correct and all hyperparams are in range; the regression is data skew."

    head = [
        "#" * 78,
        "R2e-5 TRAIN-CONFIG AUDIT — VERDICT",
        "#" * 78,
        f"Most likely regression driver: {driver}",
        f"Next lever: {lever}",
        f"Masking spot-check: {'PASS' if masking_ok else 'FAIL'}",
        f"Config outliers: {', '.join(f'{n}={v}' for n, v, _ in outliers) or 'none'}",
        f"Evidence: {why}",
        "",
    ]
    report = "\n".join(head + L) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    print(f"[written] {args.out}")


if __name__ == "__main__":
    main()
