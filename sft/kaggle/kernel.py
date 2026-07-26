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

    cfg = load_cfg(f"{DATASET}/sft/configs/qlora_t4.yaml")
    train(cfg)  # saves the PEFT adapter to cfg['output_dir']
    adapter_dir = cfg["output_dir"]

    generate_preds(cfg, adapter_dir, cfg["heldout_file"],
                   f"{WORKING}/preds_heldout.jsonl")
    generate_preds(cfg, adapter_dir, cfg["public_file"],
                   f"{WORKING}/preds_public.jsonl")

    with open(f"{WORKING}/pip_freeze.txt", "w", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    print("R2e kernel done: adapter + preds_heldout.jsonl + preds_public.jsonl written")


if __name__ == "__main__":
    main()
