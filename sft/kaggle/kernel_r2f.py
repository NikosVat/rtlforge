"""Kaggle dual-T4 entrypoint for RTLForge R2f. Human-triggered — NOT run locally.

A faithful copy of sft/kaggle/kernel.py (the R2e 2-epoch kernel). THE ONLY INTENDED
TRAINING CHANGE IS THE DATA FILE: train.jsonl -> train_r2f.jsonl (and the adapter
output dir). Hyperparameters are untouched because both kernels load the SAME
sft/configs/qlora_t4.yaml — asserted byte-for-byte by
tests/test_r2f_kernel_config_matches_r2e.py.

Two deliberate NON-hyperparameter additions R2f needs:
  1. The loss curve is emitted between the stdout sentinels === TRAIN_LOG_BEGIN ===
     / === TRAIN_LOG_END === (train_log.jsonl was lost to the Kaggle fs twice —
     stdout is the only trusted channel).
  2. preds.jsonl also covers the PROBE split (sft/data/r2f_probe.jsonl) so the
     template-memorization diagnostic can be graded offline.

CONFOUND (acknowledged, do NOT "compensate"): the corpus grew 501 -> 771, so at the
same 2 epochs the optimizer takes MORE steps than R2e/R1. This is recorded in the
run manifest; nothing is retuned to hide it (there is no $0 matched-size control).
"""
# ---- RUN MODE (line rewritten by build_and_push.sh — do not reformat) ----
SMOKE = False   # SMOKE_FLAG_LINE
import os  # noqa: E402  (script-style: deliberate post-config import, Kaggle cell order)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
SMOKE = os.environ.get("SMOKE", "1" if SMOKE else "0") not in ("", "0", "false", "False")
print(f"[mode] SMOKE={SMOKE}", flush=True)

import json  # noqa: E402
import subprocess  # noqa: E402

import torch  # noqa: E402

try:
    from kaggle_secrets import UserSecretsClient  # noqa: E402
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("[hf] token set", flush=True)
except Exception as e:
    print(f"[hf] no token ({e}) — proceeding unauthenticated", flush=True)
n = torch.cuda.device_count()
names = [torch.cuda.get_device_name(i) for i in range(n)]
print(f"[hw] torch={torch.__version__} cuda={torch.version.cuda} n_gpu={n} {names}", flush=True)
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
assert n == 2 and all("T4" in x for x in names), (
    f"WRONG ACCELERATOR: expected 2x Tesla T4, got n={n} {names}. "
    "Fix: notebook Settings > Accelerator > 'GPU T4 x2', then re-run."
)
assert os.path.isdir("/kaggle/input"), "no dataset attached"
print("[hw] inputs:", os.listdir("/kaggle/input"), flush=True)

import pathlib  # noqa: E402
import sys  # noqa: E402

os.makedirs("/kaggle/working", exist_ok=True)
pathlib.Path("/kaggle/working/pip_freeze.txt").write_text(
    subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)

# MUST precede any torch import (directly or via sft.train_qlora).
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 2nd T4 intentionally idle

import glob  # noqa: E402

_found = glob.glob("/kaggle/input/**/requirements-train.txt", recursive=True)
assert _found, f"requirements-train.txt not found under: {os.listdir('/kaggle/input')}"
DATASET = os.path.dirname(_found[0])
print(f"[setup] DATASET found at: {DATASET}", flush=True)

WORKING = "/kaggle/working"
LOCK = f"{DATASET}/requirements-train.lock.txt"


def _pip_install_lock():
    if os.path.exists(LOCK):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", LOCK])
    else:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                               "-r", f"{DATASET}/requirements-train.txt"])


def _dump_pip_freeze():
    with open(f"{WORKING}/pip_freeze.txt", "w", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)


def _emit_loss_curve(trainer):
    """Loss trajectory to STDOUT (the only channel that survived the Kaggle fs)."""
    print("=== TRAIN_LOG_BEGIN ===", flush=True)
    for h in trainer.state.log_history:
        if "loss" in h:
            print(json.dumps({"step": h.get("step"), "epoch": h.get("epoch"),
                              "loss": h["loss"]}), flush=True)
    print("=== TRAIN_LOG_END ===", flush=True)


def _write_manifest(cfg, adapter_dir, n_train):
    manifest = {
        "unit": "R2f",
        "dataset": cfg["train_file"],
        "corpus_size": n_train,
        "epochs": cfg.get("num_train_epochs"),
        "confound": "corpus 501->771 at fixed 2 epochs => more optimizer steps than R1/R2e; "
                    "acknowledged, NOT compensated (no $0 matched-size control run)",
        "decode": {"do_sample": False, "gen_max_new_tokens": cfg.get("gen_max_new_tokens")},
        "output_dir": adapter_dir,
        "preds_splits": ["held", "public", "probe"],
    }
    pathlib.Path(f"{WORKING}/r2f_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("[manifest] " + json.dumps(manifest), flush=True)


def _smoke_preflight(load_cfg, train, write_all_preds):
    import math
    cfg = load_cfg(f"{DATASET}/sft/configs/qlora_smoke.yaml")
    cfg.update(load_in_4bit=True, device="cuda:0", torch_dtype="float16",
               attn_implementation="sdpa", output_dir=f"{WORKING}/smoke_out",
               train_file=f"{DATASET}/train_r2f.jsonl",
               heldout_file=f"{DATASET}/held_out.jsonl",
               public_file=f"{DATASET}/public.jsonl")
    trainer = train(cfg)
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    assert losses and math.isfinite(losses[-1]) and losses[-1] > 0.0, f"bad smoke loss: {losses}"
    rows = write_all_preds(cfg, cfg["output_dir"], f"{WORKING}/preds.jsonl", limit=2)
    assert rows and all(r["completion"] is not None for r in rows), "smoke preds empty"
    print(f"SMOKE OK: loss={losses[-1]:.4f}, preds={len(rows)}")


def main():
    import gc

    import torch
    _pip_install_lock()
    print("[pip] lock install done", flush=True)
    sys.path.insert(0, DATASET)  # brings sft/ + bake/ packaged in the dataset

    import traceback
    for mod in ("torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate"):
        try:
            m = __import__(mod)
            print(f"[import ok] {mod}={getattr(m, '__version__', '?')}", flush=True)
        except Exception:
            print(f"=== IMPORT FAILED: {mod} ===", flush=True)
            traceback.print_exc()
            raise
    assert torch.cuda.is_available(), "no CUDA — Kaggle GPU accelerator not enabled"
    print(f"cuda device: {torch.cuda.get_device_name(0)}")

    from sft import preds_schema
    from sft.train_qlora import _load_for_infer, generate_preds, load_cfg, train, write_all_preds

    if SMOKE:
        _smoke_preflight(load_cfg, train, write_all_preds)
        _dump_pip_freeze()
        print("R2f SMOKE pre-flight done")
        return

    # === THE ONLY INTENDED CHANGE vs kernel.py: train_r2f.jsonl + r2f_adapter ===
    cfg = load_cfg(f"{DATASET}/sft/configs/qlora_t4.yaml")
    cfg.update(train_file=f"{DATASET}/train_r2f.jsonl",
           heldout_file=f"{DATASET}/held_out.jsonl",
           public_file=f"{DATASET}/public.jsonl",
           output_dir=f"{WORKING}/r2f_adapter")

    n_train = sum(1 for _ in open(cfg["train_file"], encoding="utf-8"))
    trainer = train(cfg)
    adapter_dir = cfg["output_dir"]

    _emit_loss_curve(trainer)
    _write_manifest(cfg, adapter_dir, n_train)

    print(f"[vram] before free: alloc={torch.cuda.memory_allocated()/2**30:.2f}GiB", flush=True)
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[vram] after free: alloc={torch.cuda.memory_allocated()/2**30:.2f}GiB", flush=True)

    # Greedy generations on held + public + PROBE -> one gradeable preds.jsonl,
    # with a SINGLE model load. Probe split label comes from the 'r2f_probe' filename.
    probe_file = f"{DATASET}/r2f_probe.jsonl"
    model, tokenizer = _load_for_infer(cfg, adapter_dir)
    rows = []
    for split_file in (cfg["heldout_file"], cfg["public_file"], probe_file):
        rows += generate_preds(cfg, adapter_dir, split_file, model=model, tokenizer=tokenizer)
    preds_schema.write(rows, f"{WORKING}/preds.jsonl")

    _dump_pip_freeze()
    print("R2f kernel done: adapter + preds.jsonl (held + public + probe) written")


if __name__ == "__main__":
    main()
