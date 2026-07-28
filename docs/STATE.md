# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-28
Phase: RTLForge R2 (SFT) — R2e gate FAILED; next lever = config-fix-and-rerun (epochs 3->1-2), same corpus

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [IN_PROGRESS] RTLForge R2 SFT run (R2e) — 7B QLoRA graded offline: public 0.368, held 0.833. R2 EXIT
  GATE FAILED. R2e-3: loss = genuine wrong logic (not parser). R2e-4: corpus labels CLEAN (501/501),
  zero dup; skew (seq 28% of train / 64% of failures). R2e-5: masking spot-check PASS (masking-bug ruled
  out); sole config outlier num_train_epochs=3 (>2), LR=2e-4 borderline -> DRIVER = over-fitting. Cheap
  next lever = config fix + re-run on SAME corpus BEFORE corpus rebalance. No preference/RL yet.
- [pending] RTLForge R3 preference
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = training; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b (Qwen/Qwen2.5-Coder-7B-Instruct), float16 on T4.
- Verifier is the hard oracle. Real ladder: compiles<simulates<tests_passed (gated). synthesizes is a
  PARALLEL measurement (yosys design-only, -sv) NOT a rung above compiles (iverilog design+TB, -g2012),
  so synthesizes>compiles is definitional, not a bug. latches = penalty.
- Train/eval parity (R2e): SFT reuses bake.prompts.build_prompt + extract_rtl; completion_only_loss
  masks the prompt to -100 (R2e-5 verified); ```verilog-fenced target; greedy gen, max_new_tokens=1024.

## Open risks
- R2 regression is over-determined: config over-fit (num_train_epochs=3 + LR 2e-4/cosine on 501 tiny
  examples; R2e-5) ON TOP OF corpus skew (seq under-represented; R2e-4). Fix config first (cheap), then
  data if needed. OBSERVABILITY GAP: the 7B run captured NO training loss (report_to='none', stdout not
  saved) — cannot confirm memorization; MUST capture the loss next run.
- FLAG (out of R2e-3/-4/-5 scope): host test test_kernel_ruff_clean FAILING on ruff (E402/I001/E401) in
  sft/kaggle/kernel.py — uncommitted human debugging WIP from R2e-2. R2e-3/-4/-5 touched NO kernel files.

## NEXT ACTION
Config-fix-and-rerun (per DECISIONS D27; supersedes D26 as the first lever): in sft/configs/qlora_t4.yaml
set num_train_epochs to 1-2 (consider learning_rate 2e-4->1e-4), AND capture the training loss next run
(set report_to or tee the Kaggle kernel stdout to /kaggle/working/train_log.txt). Re-run R2e on Kaggle on
the SAME 501-example corpus, pull preds.jsonl + train_log, re-grade offline in rtlforge-verifier:r0. If it
still does not beat R1 (public 0.381) on BOTH splits, fall back to the corpus rebalance (D26).

## HUMAN ACTION
The red host suite is your own uncommitted R2e-2 kernel/training WIP, which R2e-3/-4/-5 left untouched. To
clear it:
1. Decide the fate of the uncommitted sft/kaggle/kernel.py (+ the R2e-2 training WIP: qlora_t4.yaml,
   train_qlora.py, build_and_push.sh, *-metadata.json, requirements-train.lock.txt, kernel.py.bak):
   either finish + commit them as their OWN unit and restore ruff-clean, or `git stash` them.
2. Re-run `uv run --frozen pytest -q` — test_kernel_ruff_clean must go green; then report_back FLAGS
   returns to none. (NOTE: the config-fix-and-rerun lever WILL edit qlora_t4.yaml — resolve this WIP first.)
(When no manual step is pending, this section reads: HUMAN ACTION: none.)

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
