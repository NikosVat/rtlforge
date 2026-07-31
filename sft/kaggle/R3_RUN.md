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

## JOB 0 (RUN THIS FIRST) — R3-2d dtype-matched BASE baseline

**Do this before candidate generation.** R1c's public pass@1 = 0.381 was measured on an
UNQUANTIZED float16 base, but R3 generates and evaluates 4-bit NF4 (D38). Until the baseline is
re-measured under the arm's load config, the pre-registered P1/P3 criteria compare across load
configs and `sft/eval/r3_verdict.py` will REFUSE to run (`LOAD CONFIG DRIFT`).

`sft/kaggle/kernel-metadata.json` must point `code_file` at **`kernel_r3_baseline.py`** for this
job (its own kernel id, e.g. `...-r3-baseline`), then:

```bash
bash sft/kaggle/build_and_push.sh --dry-run --out sft/kaggle/dataset   # 17-file payload
```
Run SMOKE first, then the full job (Accelerator = **GPU T4 x2**):
```bash
SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh
PUSH=1 bash sft/kaggle/build_and_push.sh
```
**Do NOT `kaggle kernels push` by hand from `sft/kaggle/` (R3-2f).** The script stages the kernel
named by `kernel-metadata.json` `code_file` into `sft/kaggle/.push/` and rewrites TWO lines in that
staged copy only — `SMOKE = True|False` and `PINNED_MANIFEST_SHA`. A hand push skips both: it ships
whatever `SMOKE` the repo file happens to carry (the R3-2d SMOKE run shipped `SMOKE=False`, because
the old script rewrote the flag in `kernel_r2f.py` regardless of `code_file`) and leaves the kernel
unpinned, so a stale kernel/dataset pairing runs silently instead of aborting. Read the two lines
the script echoes before confirming the push. The payload now also ships
`sft/kaggle/{__init__,kernel_r2f,kernel_r3}.py` — the pushed kernel imports them at module level —
so editing any of those means `python sft/kaggle/payload.py freeze`, commit, and a new dataset
version.

**PASS condition — these three lines, IN THIS ORDER:**
```
[kernel] unit=R3-2d script=kernel_r3_baseline.py     <-- FIRST line, printed BEFORE any import
[preflight] payload OK: rtlforge-sft-r2e, train_rows=771, manifest sha256 <12 hex>
[budget] observed=<X.X>s/cand batch=1 projected_total=<Y.Y>h budget=9.0h verdict=OK
```
The identity line now prints ahead of the payload bootstrap and every `sft` import, so even a
crash *at import time* names the kernel (R3-2f: the first R3-2d attempt died on
`ModuleNotFoundError: No module named 'sft'` with nothing in the log identifying the run).
A `[preflight] WARNING: no PINNED_MANIFEST_SHA` line means the kernel was pushed by hand — the
kernel/dataset pairing is unverified; re-push with the script.
then `[leg A] 4-bit NF4 complete: 197 rows`, `[leg B] float16 unquantized complete: 155 rows`,
and `R3-2d kernel done`.

**ABORT immediately if:** the first line names any other script (`kernel_r3.py`, `kernel_r2f.py`);
you see `TRAIN_LOG_BEGIN`, `"unit": "R2f"`, or any adapter output (this job trains NOTHING);
or `[budget] ... verdict=ABORT` (leg A alone would not fit — re-run with a smaller split set, do
not let it run to a timeout). `STALE DATASET` / `PAYLOAD INCOMPLETE` / `HASH MISMATCH` /
`MANIFEST PIN MISMATCH` / `[bootstrap] payload root not found` all mean the attached payload is
wrong or absent — fix per step 3 below.

**SMOKE output is not gradeable and cannot be mistaken for the artifact (R3-2f):** the smoke path
writes `r3_baseline_preds.SMOKE.jsonl` with every row tagged `smoke=true`, and both
`sft.eval.grade_r2f` and `sft.pref.validate_candidates` refuse such a file
(`SMOKE ARTIFACT REFUSED`). Only the full run writes `r3_baseline_preds.jsonl`.

**Leg A is the required artifact** and is written FIRST and complete, so a session timeout during
leg B still leaves it. Download `r3_baseline_preds.jsonl` to `sft/data/r3_baseline_preds.jsonl`,
then grade OFFLINE in the verifier container and record the numbers:
```bash
WD="$(pwd -W)"
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "$WD:/w" -w /w \
    rtlforge-verifier:r0 \
    python -m sft.eval.grade_r2f --preds sft/data/r3_baseline_preds.jsonl \
        --out sft/runs/r3_baseline/grade_base_4bit.json
```
That grade — measured under the SAME load config as the arm — is what `r3_verdict` reads as its
baseline referent (D39). Leg B (float16, public only) is the reproducibility check: if it lands
near 0.381 the A-vs-B gap is quantization; if it also moved, the library stack drifted since R1c
and BOTH must be stated. Once it lands, the R2f within-dtype recomputation can finally run:
```bash
python -m sft.eval.r2f_recompare --base sft/runs/r3_baseline/grade_base_4bit.json \
    --r2f sft/runs/r2f_7b/grade_r2f.json --out sft/runs/r2f_7b/recompare_within_dtype.json
```

---

## 1. Build the payload (shared manifest, hash-verified)

The R3 pool file rides the SAME hash-pinned manifest as R2f (reused, not forked); it now
lists **17 files** including `r3_prompt_pool.jsonl` (`pool_rows=350`).

```bash
bash sft/kaggle/build_and_push.sh --dry-run --out sft/kaggle/dataset
```
Expected last lines include:
```
built payload -> .../sft/kaggle/dataset (17 files, scalars={'train_rows': 771, 'probe_rows': 30, 'public_rows': 155, 'held_rows': 12, 'pool_rows': 350})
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
`nvatopoulos/rtlforge-sft-r2e`; you push a NEW VERSION whose payload contains the 17-file
manifest with `r3_prompt_pool.jsonl`.

```bash
(cd sft/kaggle/dataset && kaggle datasets version -m "R2f+R3 payload (adds r3_prompt_pool)" -d)
(cd sft/kaggle/.push  && kaggle kernels push)   # staged copy, NOT the repo file
```

## 3. CONFIRM the NEW dataset VERSION is the one attached (the step that bit us in R2f)

Open the kernel URL → **Data** panel. Confirm the attached `nvatopoulos/rtlforge-sft-r2e`
version timestamp matches the push you just did, and that its payload has
`payload_manifest.json` with 17 files. Attaching an OLD version (no `r3_prompt_pool.jsonl`) is
exactly the R2e/R2f failure — the kernel refuses it (`STALE DATASET` / `PAYLOAD INCOMPLETE`).
Ensure EXACTLY ONE dataset is attached (the kernel hard-fails on >1).

## 4. SMOKE run first — MANDATORY (cheap T4 rehearsal), Accelerator = GPU T4 x2

SMOKE is **not optional**: it runs the throughput probe on real T4s so you see the projected
full-run wall time BEFORE committing a full session. Never launch the full run (step 5) until the
smoke log shows the three PASS lines below.

```bash
SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh          # sets SMOKE=True line, pushes
```
Save & Run All with **GPU T4 x2**. **PASS condition — these three lines, IN THIS ORDER:**
```
[kernel] unit=R3-2 script=kernel_r3.py                        <-- FIRST line (kernel identity)
[preflight] payload OK: rtlforge-sft-r2e, train_rows=771, manifest sha256 <12 hex>
[budget] observed=<X.X>s/cand batch=1 projected_total=<Y.Y>h budget=9.0h verdict=OK
```
then a small `=== BASELOSS_BEGIN === … === BASELOSS_END ===` block and
`R3 SMOKE done: 16 candidates (2 prompts x k=8)`.

**If the `[budget]` line says `verdict=ABORT`** the kernel exits non-zero and prints the exact
sharded commands: the projected wall time for one session exceeds `GEN_BUDGET_HOURS=9.0`. Do NOT
launch step 5 as a single session — go to **step 5b (sharded path)**.

### 4b. IDENTITY / ABORT GATE (mandatory — this is the check the first R3-2 run skipped)

Read the FIRST stdout line before trusting anything downstream. A correct R3 run shows, in order:
```
[kernel] unit=R3-2 script=kernel_r3.py               <-- FIRST line; kernel identity sentinel
[preflight] payload OK: rtlforge-sft-r2e, train_rows=771, manifest sha256 <12 hex>
[budget] observed=<X.X>s/cand batch=1 projected_total=<Y.Y>h budget=9.0h verdict=OK
=== BASELOSS_BEGIN === … === BASELOSS_END ===        (at the end)
```
and writes `sft/data/r3_candidates.jsonl` (unsharded) or `r3_candidates.part<i>of<N>.jsonl` (shard).

**ABORT immediately** if you see any of `TRAIN_LOG_BEGIN`, `R2f kernel done`, `"unit": "R2f"`, or any
adapter (`r2f_adapter`) output — the notebook is running the WRONG SCRIPT (`kernel_r2f`, the CLOSED
NEGATIVE arm). **A wrong-kernel run produces NO usable R3 artifact and MUST be re-run** — nothing in
its log is R3 data, do not read a single number from it:
  1. Fix `sft/kaggle/kernel-metadata.json` `code_file` to `kernel_r3.py`.
  2. Re-push the KERNEL via `PUSH=1 bash sft/kaggle/build_and_push.sh`, not just the dataset
     version (the script stages + pins it; a hand push ships an unpinned, wrong-SMOKE kernel).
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

The kernel appends+flushes each candidate as it is produced, so a killed session leaves VALID
partial JSONL; re-running the SAME session resumes (skips the `(prompt_id, candidate_idx)` already
on disk) and prints `[gen] <done>/<total> prompts elapsed=… eta=…` every 25 prompts.

## 5b. SHARDED path (only when the `[budget]` verdict was ABORT)

One T4 session cannot finish all 350×8=2800 candidates inside `GEN_BUDGET_HOURS=9.0`. Split the
pool into N sessions with `SHARD=i/N` (partition is by index over prompt_ids sorted
lexicographically; each shard is DISJOINT, and per-candidate seeds are position-independent so a
shard's candidates are byte-identical to the unsharded run). Use the exact N the abort message
printed. Example for N=4 — run each as its OWN Kaggle session (Accelerator = GPU T4 x2):
```bash
SHARD=0/4 PUSH=1 bash sft/kaggle/build_and_push.sh    # session 1 -> r3_candidates.part0of4.jsonl
SHARD=1/4 PUSH=1 bash sft/kaggle/build_and_push.sh    # session 2 -> r3_candidates.part1of4.jsonl
SHARD=2/4 PUSH=1 bash sft/kaggle/build_and_push.sh    # session 3 -> r3_candidates.part2of4.jsonl
SHARD=3/4 PUSH=1 bash sft/kaggle/build_and_push.sh    # session 4 -> r3_candidates.part3of4.jsonl
```
Each session must show `verdict=OK` for ITS shard. The BASELOSS block is emitted by shard 0 only
(it covers the whole pool and is deterministic) — parse it from shard 0's log.

Download every `r3_candidates.part<i>of<N>.jsonl` from each session's Output, then merge OFFLINE on
the host (no yosys/GPU needed — pure concat + duplicate guard):
```bash
uv run --frozen python -m sft.pref.merge_candidates \
    --parts r3_candidates.part0of4.jsonl r3_candidates.part1of4.jsonl \
            r3_candidates.part2of4.jsonl r3_candidates.part3of4.jsonl \
    --out sft/data/r3_candidates.jsonl
```
Merge HARD-FAILS on any duplicate `(prompt_id, candidate_idx)` (overlapping/duplicated shards). It
does NOT check coverage — that is step 7's `--strict` job, which catches a missing/truncated shard
as a coverage error. After merge, continue with step 7 (`validate_candidates --strict` +
`parse_baseloss`), THEN step 6's build_pairs. The merged file is byte-identical to what a single
unsharded session would have written.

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
`--strict` REQUIRES the run-config record `sft/data/r3_candidates.meta.json` (written by the
kernel next to the candidates, and carried forward by `merge_candidates` on the sharded path).
Download it alongside the candidates. It records the sampled decode params AND the load config,
and the validator asserts both against the kernel constants — a greedy-eval paste or a
different-dtype run is rejected here rather than silently graded (D38/D39).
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
