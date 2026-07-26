# R2b — Kaggle rejection-sampling run (dual T4)

Runs the locked base over the self-authored **training** tasks and writes raw
completions for `sft/build_dataset.py` to grade+filter. **Do not run until R2c
authors the training corpus** — `resolve_train_pool()` raises `EmptyTrainPool`
while `eval/tasks/train.jsonl` is missing.

## Prereqs
- Kaggle notebook, accelerator = **GPU T4 x2**.
- Base: `Qwen/Qwen2.5-Coder-7B-Instruct`, `dtype=float16` (T4 has no bf16) — same
  load as R1c (`bake.gen`). `tensor_parallel_size=2`.
- Repo checked out at the notebook working dir; existing env (vLLM already used
  for R1c). Pin nothing new.

## Steps
1. Clone/copy the repo; `cd` into it (so `sft`, `bake`, `eval` import).
2. Ensure `eval/tasks/train.jsonl` exists (R2c corpus). Without it the run aborts
   loudly with `EmptyTrainPool`.
3. Run:
   ```bash
   python -m sft.kaggle_sample
   ```
4. `n=16` samples per training task: sample 0 greedy (temp=0), 1..15 nucleus
   (temp=0.8, top_p=0.95), seeds 1234..1249, `max_new_tokens=1024`.

## Output
- `artifacts/sft/raw_completions.jsonl` (git-ignored) — one row per (task, sample):
  `task_id, split="train", sample_index, rendered_prompt, raw_completion,
  extracted_rtl, temperature, top_p, max_new_tokens, dtype, seed, base_model_id,
  base_model_sha`.
- Download it and feed to `python -m sft.build_dataset --in artifacts/sft/raw_completions.jsonl
  --heldout eval/tasks/held_out.jsonl --public eval/tasks/public.jsonl --out sft/data/train.jsonl
  --manifest sft/data/train.manifest.json` under the offline `rtlforge-verifier:r0` container.
