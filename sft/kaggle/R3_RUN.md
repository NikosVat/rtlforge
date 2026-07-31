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

### 4b. IDENTITY / ABORT GATE (mandatory — this is the check the first R3-2 run skipped)

Read the FIRST stdout line before trusting anything downstream. A correct R3 run shows, in order:
```
[kernel] unit=R3-2 script=kernel_r3.py               <-- FIRST line; kernel identity sentinel
[preflight] payload OK: rtlforge-sft-r2e, train_rows=771, manifest sha256 <12 hex>
=== BASELOSS_BEGIN === … === BASELOSS_END ===        (at the end)
```
and writes `sft/data/r3_candidates.jsonl`.

**ABORT immediately** if you see any of `TRAIN_LOG_BEGIN`, `R2f kernel done`, `"unit": "R2f"`, or any
adapter (`r2f_adapter`) output — the notebook is running the WRONG SCRIPT (`kernel_r2f`, the CLOSED
NEGATIVE arm). **A wrong-kernel run produces NO usable R3 artifact and MUST be re-run** — nothing in
its log is R3 data, do not read a single number from it:
  1. Fix `sft/kaggle/kernel-metadata.json` `code_file` to `kernel_r3.py`.
  2. Re-push the KERNEL (`kaggle kernels push`), not just the dataset version.
  3. On the Kaggle run page, confirm the executed script is `kernel_r3.py` AND the first log line is
     `[kernel] unit=R3-2 script=kernel_r3.py` before reading any numbers.
`parse_baseloss` now hard-fails on a wrong-kernel log automatically, but confirm on the run page too.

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

## 7. VALIDATE the landed artifacts BEFORE build_pairs (R3-2a ingest gate)

Run these the moment the artifacts land, and BEFORE the build_pairs command in step 6. No yosys
or GPU needed, so run on the host via `uv run --frozen` (`build_pairs` itself also calls the
structural check as an entry guard, but `--strict` coverage is operator-run and is the stronger
check). The validator report-only diagnostics (truncation proxy, empty rate, intra-prompt
diversity by source, 8-gram overlap) are FROZEN diagnostics, never gates — do not turn any of
them into a pass/fail criterion (they were pre-registered in docs/DECISIONS before any real data).

Strict validation — schema + exact seed derivation + FULL coverage (exactly the 350 pool
prompt_ids, k=8 each), plus the diagnostics:
```bash
uv run --frozen python -m sft.pref.validate_candidates \
    --candidates sft/data/r3_candidates.jsonl \
    --pool sft/data/r3_prompt_pool.jsonl --strict \
    --out sft/data/r3_candidates.validate.json
```
Expected: exit 0 and a summary like
```
[strict] OK  candidates=2800 prompts=350
  empty/ws rate:      0.0
  truncation proxy:   <n> (heuristic)
  diversity mean:     <n> distinct of k=8 (hist {...})
    - original: mean <n> over 80 prompts
    - templated_seq: mean <n> over 270 prompts
  8-gram overlap:     public <n> held <n>
```
Any non-zero exit prints `VALIDATION FAILED: <precise message naming the first offending
prompt_id/field>` — STOP and fix the payload; do NOT run build_pairs on a file that failed.
(Read the templated_seq diversity mean against the BASELOSS number: low distinct-count on the
templated sequential prompts is the direct low-entropy/memorization readout.)

Parse the BASELOSS block out of the pasted run log (the trusted stdout channel from step 6):
```bash
uv run --frozen python -m sft.kaggle.parse_baseloss \
    --stdout <paste-of-run-log>.txt --out sft/data/r3_baseloss.json
```
Expected: exit 0 and `BASELOSS parsed: originals n=40 mean_token_loss=<x>; templated_sequential
n=270 mean_token_loss=<y>`. A truncated paste (missing `=== BASELOSS_END ===`) or a missing key
exits non-zero with `PARSE FAILED: …` — re-copy the full block from the log.

Only after BOTH succeed, run the step-6 build_pairs command.
