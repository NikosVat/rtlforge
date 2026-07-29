"""Kaggle dual-T4 entrypoint for RTLForge R2e. Human-triggered — NOT run locally.

Uses ONE T4 (CUDA_VISIBLE_DEVICES=0, set before torch import); the 2nd GPU is
idle (QLoRA of a 7B fits one T4). Steps: pin the stack from the lock, print
versions, train the adapter, then generate held-out + public preds with the R1
protocol, and dump pip freeze for provenance.
"""
# ---- RUN MODE (line rewritten by build_and_push.sh — do not reformat) ----
SMOKE = False   # SMOKE_FLAG_LINE
import os  # noqa: E402  (script-style: deliberate post-config import, Kaggle cell order)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
SMOKE = os.environ.get("SMOKE", "1" if SMOKE else "0") not in ("", "0", "false", "False")
print(f"[mode] SMOKE={SMOKE}", flush=True)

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

# Βρίσκει δυναμικά πού στο καλό έκρυψε το Kaggle τα αρχεία
_found = glob.glob("/kaggle/input/**/requirements-train.txt", recursive=True)
assert _found, f"Δεν βρέθηκαν τα αρχεία! Φάκελοι στο input: {os.listdir('/kaggle/input')}"
DATASET = os.path.dirname(_found[0])
print(f"[setup] DATASET found at: {DATASET}", flush=True)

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
               train_file=f"{DATASET}/train.jsonl",
               heldout_file=f"{DATASET}/held_out.jsonl",
               public_file=f"{DATASET}/public.jsonl")
    #trainer = train(cfg)

    import traceback
    try:
        trainer = train(cfg)
    except NotImplementedError:
        print("=== TRAIN NotImplementedError ===", flush=True)
        traceback.print_exc()
        import bitsandbytes
        import torch
        print(f"[ctx] torch={torch.__version__} bnb={bitsandbytes.__version__} "
              f"4bit={cfg.get('load_in_4bit')} dtype={cfg.get('torch_dtype')} "
              f"attn={cfg.get('attn_implementation')} optim={cfg.get('optim')} "
              f"grad_ckpt={cfg.get('gradient_checkpointing')} "
              f"compile={cfg.get('torch_compile')}", flush=True)
        raise

    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    assert losses and math.isfinite(losses[-1]) and losses[-1] > 0.0, f"bad smoke loss: {losses}"

    rows = write_all_preds(cfg, cfg["output_dir"], f"{WORKING}/preds.jsonl", limit=2)
    assert rows and all(r["completion"] is not None for r in rows), "smoke preds empty"
    splits = {r["split"] for r in rows}
    assert splits == {"held", "public"}, f"SMOKE preds must cover both splits, got {splits}"
    print(f"SMOKE OK: loss={losses[-1]:.4f}, preds={len(rows)} across {sorted(splits)}")

def main():
    import gc

    import torch
    _pip_install_lock()
    print("[pip] lock install done", flush=True)

    sys.path.insert(0, DATASET)  # brings sft/ + bake/ packaged in the dataset

    # --- DEBUG PRINTS ΑΠΟ ΤΟΝ CLAUDE ---
    import os  # σε περίπτωση που λείπει
    print(f"[path] DATASET={DATASET}", flush=True)
    print(f"[path] contents: {sorted(os.listdir(DATASET))}", flush=True)
    print(f"[path] sys.path[0]={sys.path[0]}", flush=True)
    print("--------------------------------", flush=True)
    # ------------------------------------


    import traceback
    for mod in ("torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate"):
        try:
            m = __import__(mod)
            print(f"[import ok] {mod}={getattr(m, '__version__', '?')}", flush=True)
        except Exception:
            print(f"=== IMPORT FAILED: {mod} ===", flush=True)
            traceback.print_exc()
            print("--- pip freeze (grep) ---", flush=True)
            fr = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                capture_output=True, text=True).stdout
            for line in fr.splitlines():
                if any(k in line.lower() for k in
                       ("torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate")):
                    print("  ", line, flush=True)
            raise
    assert torch.cuda.is_available(), "no CUDA — Kaggle GPU accelerator not enabled"
    print(f"cuda device: {torch.cuda.get_device_name(0)}")

    #from sft.train_qlora import load_cfg, train, write_all_preds

    import traceback
    try:
        from sft.train_qlora import load_cfg, train, write_all_preds
    except ModuleNotFoundError:
        print("=== IMPORT FAILED ===", flush=True)
        traceback.print_exc()
        print("--- sft/ tree ---", flush=True)
        for p in sorted(pathlib.Path(DATASET).rglob("*.py")):
            print("  ", p.relative_to(DATASET), flush=True)
        raise

    if SMOKE:
        import traceback
        try:
            _smoke_preflight(load_cfg, train, write_all_preds)
        except FileNotFoundError:
            print("=== SMOKE FileNotFoundError ===", flush=True)
            traceback.print_exc()
            print("--- cfg the smoke used ---", flush=True)
            cfg = load_cfg(f"{DATASET}/sft/configs/qlora_smoke.yaml")
            import json
            print(json.dumps(cfg, indent=2, default=str), flush=True)
            print("--- DATASET tree ---", flush=True)
            for p in sorted(pathlib.Path(DATASET).rglob("*")):
                if p.is_file():
                    print("  ", p.relative_to(DATASET), flush=True)
            raise
        _dump_pip_freeze()
        print("R2e SMOKE pre-flight done")
        return

    cfg = load_cfg(f"{DATASET}/sft/configs/qlora_t4.yaml")
    cfg.update(train_file=f"{DATASET}/train.jsonl",
           heldout_file=f"{DATASET}/held_out.jsonl",
           public_file=f"{DATASET}/public.jsonl",
           output_dir=f"{WORKING}/r2e_adapter")
    #train(cfg)  # saves the PEFT adapter to cfg['output_dir']
    #adapter_dir = cfg["output_dir"]

    trainer = train(cfg)
    adapter_dir = cfg["output_dir"]

    # --- MEMORY CLEANUP ---

    print(f"[vram] before free: alloc={torch.cuda.memory_allocated()/2**30:.2f}GiB "
          f"reserved={torch.cuda.memory_reserved()/2**30:.2f}GiB", flush=True)
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[vram] after free: alloc={torch.cuda.memory_allocated()/2**30:.2f}GiB "
          f"reserved={torch.cuda.memory_reserved()/2**30:.2f}GiB", flush=True)
    # ----------------------

    # Greedy generations on BOTH splits -> one gradeable preds.jsonl (canonical
    # {id,split,completion} schema; graded offline by sft/grade_preds.py).
    write_all_preds(cfg, adapter_dir, f"{WORKING}/preds.jsonl")

    _dump_pip_freeze()
    print("R2e kernel done: adapter + preds.jsonl (held + public) written")


if __name__ == "__main__":
    main()
