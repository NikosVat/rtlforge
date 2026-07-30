# R3 candidate-generation Kaggle run — operator checklist (strictly ordered)

Human-run GPU job (the laptop has no GPU). **NO TRAINING happens here.** R3 initializes from
BASE (`Qwen/Qwen2.5-Coder-7B-Instruct`); the R2f adapter is a retained negative-result
artifact and is NOT loaded. The kernel (`sft/kaggle/kernel_r3.py`) emits exactly two things:
SAMPLED candidate completions (`r3_candidates.jsonl`) and the `=== BASELOSS_… ===` block.

Decode note: candidate generation is **SAMPLED** (k=8, temperature 0.8, top_p 0.95, base
seed 20260729, per-candidate seed 20260729+idx). This is deliberately NOT the eval decode —
the R1c greedy eval config is untouched (locked by `tests/test_r3_decode_separation.py`).

Prereqs: `~/.kaggle/kaggle.json` present; run from the repo root in Git Bash.

---

## 1. Build the payload (shared manifest, hash-verified)

The R3 pool file rides the SAME hash-pinned manifest as R2f (reused, not forked); it now
lists **14 files** including `r3_prompt_pool.jsonl` (`pool_rows=350`).

```bash
bash sft/kaggle/build_and_push.sh --dry-run --out sft/kaggle/dataset
```
Expected last lines include:
```
built payload -> .../sft/kaggle/dataset (14 files, scalars={'train_rows': 771, 'probe_rows': 30, 'public_rows': 155, 'held_rows': 12, 'pool_rows': 350})
dry-run: payload assembled at sft/kaggle/dataset (no kernel edit, no push)
```
If it prints `build: repo missing ...` or `build: hash drift ...`, STOP — a pinned file
changed since it was frozen. Re-freeze only if intended: `python sft/kaggle/payload.py freeze`,
then commit, then rebuild.

Sanity (the R3 pool really is in the payload):
```bash
test -f sft/kaggle/dataset/r3_prompt_pool.jsonl && echo OK
```

## 2. Point the kernel at kernel_r3.py, push a NEW dataset VERSION + the kernel

`sft/kaggle/kernel-metadata.json` must run **`kernel_r3.py`** (not `kernel_r2f.py`) as its own
kernel id (e.g. `...-r3-candidates`). Confirm that before pushing. The dataset slug stays
`nvatopoulos/rtlforge-sft-r2e`; you push a NEW VERSION whose payload contains the 14-file
manifest with `r3_prompt_pool.jsonl`.

```bash
(cd sft/kaggle/dataset && kaggle datasets version -m "R2f+R3 payload (adds r3_prompt_pool)" -d)
(cd sft/kaggle        && kaggle kernels push)
```

## 3. CONFIRM the NEW dataset VERSION is the one attached (the step that bit us in R2f)

Open the kernel URL → **Data** panel. Confirm the attached `nvatopoulos/rtlforge-sft-r2e`
version timestamp matches the push you just did, and that its payload has
`payload_manifest.json` with 14 files. Attaching an OLD version (no `r3_prompt_pool.jsonl`) is
exactly the R2e/R2f failure — the kernel refuses it (`STALE DATASET` / `PAYLOAD INCOMPLETE`).
Ensure EXACTLY ONE dataset is attached (the kernel hard-fails on >1).

## 4. SMOKE run first (cheap T4 rehearsal), Accelerator = GPU T4 x2

```bash
SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh          # sets SMOKE=True line, pushes
```
Save & Run All with **GPU T4 x2**. Expected in the log, EARLY (within ~1s, before any pip):
```
[preflight] payload OK: rtlforge-sft-r2e, train_rows=771, manifest sha256 <12 hex>
```
then a small `=== BASELOSS_BEGIN === … === BASELOSS_END ===` block and
`R3 SMOKE done: 16 candidates (2 prompts x k=8)`.

**If instead you see `STALE DATASET` / `AMBIGUOUS DATASET` / `PAYLOAD INCOMPLETE` /
`ROW COUNT MISMATCH` / `HASH MISMATCH`:** the attached payload is wrong. Go back to step 3 and
attach the fresh version (detach all others), then re-run. Do NOT hand-copy files — rebuild
via step 1.

## 5. Full run

```bash
PUSH=1 bash sft/kaggle/build_and_push.sh                   # SMOKE defaults to False
```
Save & Run All (GPU T4 x2). Expected: the same `[preflight] payload OK` line, the `BASELOSS`
block, then `R3 kernel done: r3_candidates.jsonl + BASELOSS block written (no training)`.

Outputs (in `/kaggle/working`, the Output tab):
- `r3_candidates.jsonl` — sampled candidates `{prompt_id, candidate_idx, seed, completion}`
- `r3_manifest.json`    — base_model, k, the sampling decode, the untouched eval decode
- `pip_freeze.txt`      — env provenance

## 6. Copy back (the trusted channel for the base-loss numbers is STDOUT)

Copy from the run log, INCLUDING the preflight line and BOTH baseloss sentinels:
```
[preflight] payload OK: rtlforge-sft-r2e, train_rows=771, manifest sha256 <12 hex>
=== BASELOSS_BEGIN ===
{"note": ..., "originals": {"n":..., "mean_token_loss":...}, "templated_sequential": {...}}
=== BASELOSS_END ===
```
Download `r3_candidates.jsonl` from Output and place it at **`sft/data/r3_candidates.jsonl`**.
Paste the BASELOSS block + the preflight line into the R3 RESULTS entry. Then, OFFLINE in the
verifier container, verify + build pairs (STEP 3) and NEVER on the host (host has no yosys):

```bash
WD="$(pwd -W)"
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "$WD:/w" -w /w \
    rtlforge-verifier:r0 \
    python -m sft.pref.build_pairs --seed 20260729 \
        --candidates sft/data/r3_candidates.jsonl --out sft/data/r3_pairs.jsonl
```
Expected: `pairs=… per_source=… seq_share<=35% … guard_ok=True`, plus `r3_pairs.report.json`.
The pre-registered verdict (`sft/eval/r3_verdict.py`) runs later, once an R3 model is graded;
its thresholds are frozen — do not touch them.
