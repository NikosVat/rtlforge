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

FAIL-FAST PREFLIGHT (R2f-2b): the R2e run died 60s into pip only to learn
train_r2f.jsonl was never in the attached dataset. _preflight() now runs FIRST — a
stdlib-only, hash-pinned check of the payload against payload_manifest.json — before
any pip/network/torch work, in BOTH the smoke and full paths. A stale/hand-copied
payload is now unrunnable. Module top-level is import-safe (no torch, no GPU asserts)
so the host tests can drive _preflight/_pip_install_lock directly.

CONFOUND (acknowledged, do NOT "compensate"): the corpus grew 501 -> 771, so at the
same 2 epochs the optimizer takes MORE steps than R2e/R1. This is recorded in the
run manifest; nothing is retuned to hide it (there is no $0 matched-size control).
"""
# ---- RUN MODE (line rewritten by build_and_push.sh — do not reformat) ----
SMOKE = False   # SMOKE_FLAG_LINE
PINNED_MANIFEST_SHA = ""   # PINNED_MANIFEST_SHA_LINE
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
SMOKE = os.environ.get("SMOKE", "1" if SMOKE else "0") not in ("", "0", "false", "False")

WORKING = "/kaggle/working"
MANIFEST_NAME = "payload_manifest.json"
# scalar name -> payload file whose non-empty line count it pins (kept in lockstep
# with sft/kaggle/payload.py ROW_SCALARS; both derive from the same manifest).
ROW_SCALARS = {
    "train_rows": "train_r2f.jsonl",
    "probe_rows": "r2f_probe.jsonl",
    "public_rows": "public.jsonl",
    "held_rows": "held_out.jsonl",
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_rows(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for ln in f if ln.strip())


def _preflight(input_root="/kaggle/input", working=WORKING, *, pinned_manifest_sha=None):
    """Stdlib-only, hash-pinned payload validation — runs BEFORE any pip/network/torch.

    Order is deliberate so each failure mode gets a DISTINCT message: ambiguous
    dataset -> missing manifest (STALE) -> missing file -> wrong row count (truncation)
    -> hash drift (byte flip). Returns (DATASET, info); raises RuntimeError on any
    failure. Also writes working/r2f_preflight.json so the grade is traceable to an
    exact payload even on the smoke path.
    """
    # 1. DATASET resolution: EXACTLY ONE requirements-train.txt (first-match-wins is
    #    how a stale dataset got silently selected in R2e).
    found = sorted(glob.glob(f"{input_root}/**/requirements-train.txt", recursive=True))
    if len(found) == 0:
        inputs = os.listdir(input_root) if os.path.isdir(input_root) else "MISSING"
        raise RuntimeError(
            f"STALE DATASET: no requirements-train.txt under {input_root} (inputs: {inputs}). "
            "Attach the current R2f dataset version (see sft/kaggle/R2F_RUN.md).")
    if len(found) > 1:
        raise RuntimeError(
            "AMBIGUOUS DATASET: >1 requirements-train.txt attached, cannot pick one:\n  "
            + "\n  ".join(found)
            + "\nDetach all but the current R2f dataset (see sft/kaggle/R2F_RUN.md).")
    DATASET = os.path.dirname(found[0])
    slug = os.path.basename(DATASET)

    # 2. manifest present? (absent => the attached payload predates R2f)
    man_path = os.path.join(DATASET, MANIFEST_NAME)
    if not os.path.exists(man_path):
        raise RuntimeError(
            "STALE DATASET: attached payload predates R2f. Push and attach the current "
            "version (see sft/kaggle/R2F_RUN.md step 3). "
            f"DATASET={DATASET} contains: {sorted(os.listdir(DATASET))}")
    manifest = json.loads(pathlib.Path(man_path).read_text(encoding="utf-8"))
    man_sha = _sha256(man_path)

    # 2b. MANIFEST PIN (R3-2f): build_and_push.sh writes the manifest sha256 of the payload it
    #     built into the kernel it pushes. A kernel run against a DIFFERENT dataset version is
    #     the "new dataset version, stale kernel" pairing that cost the R2f session — abort loud.
    if pinned_manifest_sha:
        if man_sha != pinned_manifest_sha:
            raise RuntimeError(
                f"MANIFEST PIN MISMATCH: this kernel was pushed against manifest sha256 "
                f"{pinned_manifest_sha[:12]} but the attached payload's manifest is "
                f"{man_sha[:12]} ({DATASET}). Kernel and dataset version are out of step — "
                "rebuild + repush BOTH (sft/kaggle/build_and_push.sh).")
    else:
        print("[preflight] WARNING: no PINNED_MANIFEST_SHA in this kernel — kernel/dataset "
              "pairing is UNVERIFIED (push via sft/kaggle/build_and_push.sh to pin it)", flush=True)

    # 3. every manifest-listed file exists NOW (catches r2f_probe.jsonl, which under
    #    the old ordering would not have failed until after training completed).
    for e in manifest["files"]:
        if not os.path.exists(os.path.join(DATASET, e["dst"])):
            raise RuntimeError(
                f"PAYLOAD INCOMPLETE: manifest lists {e['dst']} but it is missing from "
                f"{DATASET}. Rebuild + repush the payload (sft/kaggle/build_and_push.sh).")

    # 4. row counts match manifest scalars (truncation -> distinct message, before hashes)
    scalars = manifest["scalars"]
    for name, fname in ROW_SCALARS.items():
        want = scalars[name]
        got = _count_rows(os.path.join(DATASET, fname))
        if got != want:
            raise RuntimeError(
                f"ROW COUNT MISMATCH: {fname} has {got} rows, manifest {name}={want}. "
                "Payload is truncated/wrong — rebuild + repush.")

    # 5. sha256 of every listed file matches the manifest (byte flip -> hard fail)
    for e in manifest["files"]:
        actual = _sha256(os.path.join(DATASET, e["dst"]))
        if actual != e["sha256"]:
            raise RuntimeError(
                f"HASH MISMATCH: {e['dst']} expected {e['sha256']} got {actual}. "
                "Payload was hand-edited or corrupted — rebuild + repush.")

    line = (f"[preflight] payload OK: {slug}, train_rows={scalars['train_rows']}, "
            f"manifest sha256 {man_sha[:12]}")
    print(line, flush=True)
    info = {"slug": slug, "dataset": DATASET, "manifest_sha256": man_sha,
            "scalars": scalars, "line": line}
    os.makedirs(working, exist_ok=True)
    pathlib.Path(f"{working}/r2f_preflight.json").write_text(json.dumps(info, indent=2))
    return DATASET, info


def _hw_check():
    """GPU/accelerator asserts + HF token — Kaggle-only, so out of module top-level."""
    # Import torch with BOTH T4s visible so the accelerator check below actually sees n=2.
    # (Do NOT set CUDA_VISIBLE_DEVICES before this import — that masks the 2nd T4 from torch and
    # makes device_count()==1, which both breaks this assert and hid the real hardware. The 2nd
    # T4 is idled AFTER the check; the workload pins to GPU0 via device_map={"": 0}.)
    import torch
    try:
        from kaggle_secrets import UserSecretsClient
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
        "Fix: notebook Settings > Accelerator > 'GPU T4 x2', then re-run.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 2nd T4 intentionally idle (post-check)
    print("[hw] inputs:", os.listdir("/kaggle/input"), flush=True)
    os.makedirs(WORKING, exist_ok=True)
    pathlib.Path(f"{WORKING}/pip_freeze.txt").write_text(
        subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)


def _pip_install_lock(DATASET):
    lock = f"{DATASET}/requirements-train.lock.txt"
    if os.path.exists(lock):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", lock])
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
    preflight = {}
    pf = pathlib.Path(f"{WORKING}/r2f_preflight.json")
    if pf.exists():
        preflight = json.loads(pf.read_text(encoding="utf-8"))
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
        "preflight": preflight,  # payload provenance -> R2f-3 grade is traceable
    }
    pathlib.Path(f"{WORKING}/r2f_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("[manifest] " + json.dumps(manifest), flush=True)


def _smoke_preflight(DATASET, load_cfg, train, write_all_preds):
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

    # PREFLIGHT FIRST — hash-pinned payload check before any pip/network/torch work,
    # so a stale/wrong dataset fails in <1s instead of 60s into pip.
    print(f"[mode] SMOKE={SMOKE}", flush=True)
    DATASET, _pf = _preflight(pinned_manifest_sha=PINNED_MANIFEST_SHA)

    _hw_check()
    _pip_install_lock(DATASET)
    print("[pip] lock install done", flush=True)

    import torch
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
        _smoke_preflight(DATASET, load_cfg, train, write_all_preds)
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
