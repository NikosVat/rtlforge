# R2f Kaggle run — operator checklist (strictly ordered)

Human-run GPU job (the laptop has no GPU). The ONLY training change vs R2e is the
dataset: `train_r2f.jsonl` (771) instead of `train.jsonl`. Everything else —
LoRA/LR/epochs/batch/precision — is unchanged (same `sft/configs/qlora_t4.yaml`).

**Why this checklist changed (R2f-2b):** the previous run died 60s into pip because
`train_r2f.jsonl` was never in the pushed dataset — it was a manual `cp` afterthought.
The payload is now built from a hash-pinned manifest, and the kernel refuses to run on
a stale/wrong payload (`_preflight`). Do every step in order; do not skip step 3's
VERSION confirmation — that is the step that failed last time.

Prereqs: `~/.kaggle/kaggle.json` present; run from the repo root in Git Bash.

---

## 1. Build the payload (manifest-pinned, hash-verified)

```bash
bash sft/kaggle/build_and_push.sh --dry-run --out sft/kaggle/dataset
```
Expected last two lines:
```
built payload -> .../sft/kaggle/dataset (13 files, scalars={'train_rows': 771, 'probe_rows': 30, 'public_rows': 155, 'held_rows': 12})
dry-run: payload assembled at sft/kaggle/dataset (no kernel edit, no push)
```
If it prints `build: repo missing ...` or `build: hash drift ...`, STOP — the corpus
changed since it was frozen. Re-freeze only if the change is intended:
`python sft/kaggle/payload.py freeze` then commit, then rebuild.

Sanity (both R2f data files really are in the payload):
```bash
test -f sft/kaggle/dataset/train_r2f.jsonl && test -f sft/kaggle/dataset/r2f_probe.jsonl && echo OK
```

## 2. Push a NEW dataset VERSION + the kernel

The dataset slug stays `nvatopoulos/rtlforge-sft-r2e`; you push a NEW VERSION whose
payload contains `payload_manifest.json` + `train_r2f.jsonl` (the old versions do not).
**HISTORICAL — R2f is a CLOSED NEGATIVE arm and these commands no longer run (R3-2g).** The two
hand commands below were the raw push path; it is now closed. `sft/kaggle/kernel-metadata.json` is
a sentinel (`code_file: __USE_build_and_push.sh__`, which does not exist), so a bare
`kaggle kernels push` from `sft/kaggle/` fails, and `build_and_push.sh` derives the kernel id from
the staged file's `KERNEL_UNIT` — which `kernel_r2f.py` does not declare. Re-running this arm would
mean tagging that kernel first. Kept for provenance only:

```bash
(cd sft/kaggle/dataset && kaggle datasets version -m "R2f payload (manifest-pinned)" -d)   # CLOSED
(cd sft/kaggle/.push  && kaggle kernels push)                                              # CLOSED
```
Expected: dataset version uploads; `kaggle kernels push` prints the kernel URL.

## 3. Confirm the NEW dataset VERSION is the one attached (the step that failed)

Open the kernel URL → **Data** panel. Confirm the attached
`nvatopoulos/rtlforge-sft-r2e` version's timestamp matches the push you just did.
Attaching an OLD version (no manifest) is exactly the R2e failure — the kernel will
refuse it (`STALE DATASET`). Ensure EXACTLY ONE dataset is attached (the kernel
hard-fails on >1).

## 4. SMOKE run first (cheap T4 rehearsal), Accelerator = GPU T4 x2

Rebuild+push with the smoke flag, then Save & Run All with **GPU T4 x2**:
```bash
SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh          # sets SMOKE=True line, pushes
```
Expected in the log, EARLY (within ~1s, before any pip):
```
[preflight] payload OK: rtlforge-sft-r2e, train_rows=771, manifest sha256 <12 hex>
```
then `SMOKE OK: loss=...` and `R2f SMOKE pre-flight done`.

**If instead you see `STALE DATASET` / `AMBIGUOUS DATASET` / `PAYLOAD INCOMPLETE` /
`ROW COUNT MISMATCH` / `HASH MISMATCH`:** the attached payload is wrong. Go back to
step 3 and attach the fresh version you just pushed (detach all others), then re-run.
Do NOT hand-copy files into the dataset — rebuild via step 1.

## 5. Full run

```bash
PUSH=1 bash sft/kaggle/build_and_push.sh                   # SMOKE defaults to False
```
Save & Run All (GPU T4 x2). Expected: the same `[preflight] payload OK` line, then
end-of-log `R2f kernel done: adapter + preds.jsonl (held + public + probe) written`.

Outputs (in `/kaggle/working`, the Output tab):
- `r2f_adapter/`        — the PEFT LoRA adapter
- `preds.jsonl`         — greedy preds for held + public + probe ({id,split,completion})
- `r2f_manifest.json`   — corpus_size=771, decode, the acknowledged step-count confound,
                          and the `preflight` block (slug + manifest sha256 = provenance)
- `r2f_preflight.json`  — the payload record the grade traces back to
- `pip_freeze.txt`      — env provenance

## 6. Copy back (the trusted channel is STDOUT)

Copy from the run log, INCLUDING both sentinel lines and the preflight line:
```
[preflight] payload OK: rtlforge-sft-r2e, train_rows=771, manifest sha256 <12 hex>
=== TRAIN_LOG_BEGIN ===
{...per-step {step,epoch,loss}...}
=== TRAIN_LOG_END ===
```
Download from Output: `preds.jsonl`, `r2f_manifest.json`, `r2f_preflight.json`,
`pip_freeze.txt`. Put `preds.jsonl` at `sft/runs/r2f/preds.jsonl`, paste the loss
block + the preflight line into the R2f-3 RESULTS entry. Then grade offline (R2f-3):

```bash
WD="$(pwd -W)"
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "$WD:/w" -w /w \
    rtlforge-verifier:r0 \
    python -m sft.eval.grade_r2f --preds sft/runs/r2f/preds.jsonl --out sft/runs/r2f/grade_r2f.json
python -m sft.eval.r2f_verdict --baseline <R1_baseline_grade.json> \
    --r2f sft/runs/r2f/grade_r2f.json --out sft/runs/r2f/verdict.json
```
Expected: grade prints `public:/held:/probe:` pass@1 (FAILS LOUDLY on decode drift);
verdict prints `"pass": true|false` with W1-W4 + the template-memorization delta. The
verdict is frozen — do not touch its thresholds.
