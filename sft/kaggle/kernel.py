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


def _smoke_preflight(load_cfg, train, generate_preds):
    """GPU-path validation the laptop can't provide: the REAL quantized path
    (4-bit/cuda/fp16) on the tiny model, 2 steps + 2 preds. Cheap sanity for the
    T4 stack before spending the 7B run."""
    import json as _json
    import math

    cfg = load_cfg(f"{DATASET}/sft/configs/qlora_smoke.yaml")
    cfg.update(load_in_4bit=True, device="cuda:0", torch_dtype="float16",
               attn_implementation="sdpa", output_dir=f"{WORKING}/smoke_out")
    trainer = train(cfg)
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    assert losses and math.isfinite(losses[-1]) and losses[-1] > 0.0, f"bad smoke loss: {losses}"

    mini = f"{WORKING}/mini_held.jsonl"
    src = [_json.loads(l) for l in open(cfg["heldout_file"], encoding="utf-8") if l.strip()][:2]
    with open(mini, "w", encoding="utf-8") as f:
        for r in src:
            f.write(_json.dumps(r) + "\n")
    preds = generate_preds(cfg, cfg["output_dir"], mini, f"{WORKING}/preds_smoke.jsonl")
    assert preds and all(p.get("completion") is not None for p in preds), "smoke preds empty"
    print(f"SMOKE OK: loss={losses[-1]:.4f}, preds={len(preds)}")


def main():
    _pip_install_lock()
    sys.path.insert(0, DATASET)  # brings sft/ + bake/ packaged in the dataset

    import torch
    import transformers
    import trl
    import bitsandbytes

    print(f"torch={torch.__version__} transformers={transformers.__version__} "
          f"trl={trl.__version__} bitsandbytes={bitsandbytes.__version__}")
    assert torch.cuda.is_available(), "no CUDA — Kaggle GPU accelerator not enabled"
    print(f"cuda device: {torch.cuda.get_device_name(0)}")

    from sft.train_qlora import generate_preds, load_cfg, train

    if os.environ.get("SMOKE") == "1":
        _smoke_preflight(load_cfg, train, generate_preds)
        _dump_pip_freeze()
        print("R2e SMOKE pre-flight done")
        return

    cfg = load_cfg(f"{DATASET}/sft/configs/qlora_t4.yaml")
    train(cfg)  # saves the PEFT adapter to cfg['output_dir']
    adapter_dir = cfg["output_dir"]

    generate_preds(cfg, adapter_dir, cfg["heldout_file"],
                   f"{WORKING}/preds_heldout.jsonl")
    generate_preds(cfg, adapter_dir, cfg["public_file"],
                   f"{WORKING}/preds_public.jsonl")

    _dump_pip_freeze()
    print("R2e kernel done: adapter + preds_heldout.jsonl + preds_public.jsonl written")


if __name__ == "__main__":
    main()
