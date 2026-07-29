# R2f Kaggle run — operator checklist

Human-run GPU job (the laptop has no GPU). Copies the R2e procedure; the ONLY
training change is the dataset: `train_r2f.jsonl` (771) instead of `train.jsonl`
(501). Everything else — LoRA/LR/epochs/batch/precision — is unchanged because the
kernel loads the same `sft/configs/qlora_t4.yaml`. Each step lists its exact command
and the expected result. You do not need to open any `.py` to run this.

Prereqs: `~/.kaggle/kaggle.json` present; Docker Desktop running; run from the repo
root in Git Bash.

---

## 1. Assemble the dataset dir (adds the two R2f data files)

```bash
bash sft/kaggle/build_and_push.sh          # assembles sft/kaggle/dataset/ (R2e base)
cp sft/data/train_r2f.jsonl  sft/kaggle/dataset/train_r2f.jsonl
cp sft/data/r2f_probe.jsonl  sft/kaggle/dataset/r2f_probe.jsonl
```
Expected: `assembled + validated dataset dir -> .../sft/kaggle/dataset`, and the two
`cp`s leave `train_r2f.jsonl` + `r2f_probe.jsonl` in that dir. (build_and_push also
packages `held_out.jsonl`, `public.jsonl`, `sft/`, `bake/`, configs, and the lock.)

## 2. Point the kernel at kernel_r2f.py + a NEW slug (do not overwrite R2e)

Edit `sft/kaggle/kernel-metadata.json`:
```json
"id": "nvatopoulos/rtlforge-sft-r2f-train",
"code_file": "kernel_r2f.py",
```
Leave `"dataset_sources": ["nvatopoulos/rtlforge-sft-r2e"]`, `enable_gpu: true`.
Expected: the pushed kernel runs `kernel_r2f.py` and is a new kernel, not the R2e one.

## 3. Push the dataset version + the kernel

```bash
(cd sft/kaggle/dataset && kaggle datasets version -m "R2f corpus (train_r2f + probe)" -d)
(cd sft/kaggle       && kaggle kernels push)
```
Expected: dataset version uploads; `kaggle kernels push` prints the kernel URL.

## 4. Run on Kaggle — Accelerator = GPU T4 x2

Open the kernel URL → Settings → Accelerator → **GPU T4 x2** → Save & Run All. The
kernel asserts `n==2` T4s and stops early if not. Expected end-of-log line:
`R2f kernel done: adapter + preds.jsonl (held + public + probe) written`.

Where things land (in `/kaggle/working`, the notebook Output tab):
- `r2f_adapter/`        — the PEFT LoRA adapter
- `preds.jsonl`         — greedy preds for **held + public + probe** ({id,split,completion})
- `r2f_manifest.json`   — dataset, corpus_size=771, the acknowledged step-count confound
- `pip_freeze.txt`      — env provenance

## 5. Copy back (the trusted channel is STDOUT, not the fs)

From the run log, copy the loss curve **including both sentinel lines**:
```
=== TRAIN_LOG_BEGIN ===
{...per-step {step,epoch,loss}...}
=== TRAIN_LOG_END ===
```
Download from Output: `preds.jsonl`, `r2f_manifest.json`, `pip_freeze.txt`. Put
`preds.jsonl` at `sft/runs/r2f/preds.jsonl` and paste the loss block into the R2f-3
RESULTS entry. (train_log.jsonl was lost to the Kaggle fs twice — the sentinels are
authoritative.)

## 6. Grade offline + apply the pre-registered verdict (R2f-3, in the container)

```bash
WD="$(pwd -W)"
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "$WD:/w" -w /w \
    rtlforge-verifier:r0 \
    python -m sft.eval.grade_r2f --preds sft/runs/r2f/preds.jsonl --out sft/runs/r2f/grade_r2f.json
python -m sft.eval.r2f_verdict --baseline <R1_baseline_grade.json> \
    --r2f sft/runs/r2f/grade_r2f.json --out sft/runs/r2f/verdict.json
```
Expected: grade prints `public:/held:/probe:` pass@1 lines (and FAILS LOUDLY if the
decode config drifted from R1c); the verdict prints `"pass": true|false` with W1-W4
and the template-memorization delta. The verdict is frozen — do not touch its
thresholds.
