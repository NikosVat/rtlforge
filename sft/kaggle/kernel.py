"""Kaggle dual-T4 entrypoint for RTLForge R2e. Human-triggered — NOT run locally.

Uses ONE T4 (CUDA_VISIBLE_DEVICES=0, set before torch import); the 2nd GPU is
idle (QLoRA of a 7B fits one T4). Steps: pin the stack from the lock, print
versions, train the adapter, then generate held-out + public preds with the R1
protocol, and dump pip freeze for provenance.
"""
import os

# MUST precede any torch import (directly or via sft.train_qlora).
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 2nd T4 intentionally idle

import subprocess
import sys

DATASET = "/kaggle/input/rtlforge-sft-r2e"
WORKING = "/kaggle/working"
LOCK = f"{DATASET}/requirements-train.lock.txt"


def _pip_install_lock():
    """Install the exact resolved SFT stack (transformers/trl/peft/... ) — torch
    is deliberately absent from the lock so Kaggle's CUDA torch stays untouched."""
    if os.path.exists(LOCK):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", LOCK])
    else:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                               "-r", f"{DATASET}/requirements-train.txt"])


def _dump_pip_freeze():
    """Always write the authoritative Kaggle env lock (bitsandbytes+torch pinned
    here, committed in R2e-2)."""
    with open(f"{WORKING}/pip_freeze.txt", "w", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)


def _smoke_preflight(load_cfg, train, write_all_preds):
    """GPU-path validation the laptop can't provide: the REAL quantized path
    (4-bit/cuda/fp16) on the tiny model, 2 steps + a true end-to-end preds
    rehearsal (train -> adapter -> preds.jsonl on 2 of EACH split -> gradeable).
    Cheap sanity for the T4 stack before spending the 7B run."""
    import math

    cfg = load_cfg(f"{DATASET}/sft/configs/qlora_smoke.yaml")
    # Point the split paths at the Kaggle dataset copies (the yaml defaults are
    # laptop-relative eval/tasks/*), and force the real T4 quantized path.
    cfg.update(load_in_4bit=True, device="cuda:0", torch_dtype="float16",
               attn_implementation="sdpa", output_dir=f"{WORKING}/smoke_out",
               heldout_file=f"{DATASET}/held_out.jsonl",
               public_file=f"{DATASET}/public.jsonl")
    trainer = train(cfg)
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    assert losses and math.isfinite(losses[-1]) and losses[-1] > 0.0, f"bad smoke loss: {losses}"

    rows = write_all_preds(cfg, cfg["output_dir"], f"{WORKING}/preds.jsonl", limit=2)
    assert rows and all(r["completion"] is not None for r in rows), "smoke preds empty"
    splits = {r["split"] for r in rows}
    assert splits == {"held", "public"}, f"SMOKE preds must cover both splits, got {splits}"
    print(f"SMOKE OK: loss={losses[-1]:.4f}, preds={len(rows)} across {sorted(splits)}")


def main():
    _pip_install_lock()
    sys.path.insert(0, DATASET)  # brings sft/ + bake/ packaged in the dataset

    import bitsandbytes
    import torch
    import transformers
    import trl

    print(f"torch={torch.__version__} transformers={transformers.__version__} "
          f"trl={trl.__version__} bitsandbytes={bitsandbytes.__version__}")
    assert torch.cuda.is_available(), "no CUDA — Kaggle GPU accelerator not enabled"
    print(f"cuda device: {torch.cuda.get_device_name(0)}")

    from sft.train_qlora import load_cfg, train, write_all_preds

    if os.environ.get("SMOKE") == "1":
        _smoke_preflight(load_cfg, train, write_all_preds)
        _dump_pip_freeze()
        print("R2e SMOKE pre-flight done")
        return

    cfg = load_cfg(f"{DATASET}/sft/configs/qlora_t4.yaml")
    train(cfg)  # saves the PEFT adapter to cfg['output_dir']
    adapter_dir = cfg["output_dir"]

    # Greedy generations on BOTH splits -> one gradeable preds.jsonl (canonical
    # {id,split,completion} schema; graded offline by sft/grade_preds.py).
    write_all_preds(cfg, adapter_dir, f"{WORKING}/preds.jsonl")

    _dump_pip_freeze()
    print("R2e kernel done: adapter + preds.jsonl (held + public) written")


if __name__ == "__main__":
    main()
