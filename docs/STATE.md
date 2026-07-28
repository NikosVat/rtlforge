# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-28
Phase: RTLForge R2 (SFT) — R2e config-fixed (epochs 3->2); R2 gate OPEN, awaiting human 2-epoch re-run

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [IN_PROGRESS] RTLForge R2 SFT run (R2e) — R2e_7b (3 epochs) FAILED: public 0.368<0.381, held 0.833<1.0.
  Diagnosed: wrong logic (R2e-3), labels clean/skew (R2e-4), masking PASS + overfit driver (R2e-5).
  R2e-6 config-fix LANDED (host-only): num_train_epochs 3->2 (LR held 2e-4), + JsonlLossLogger writes
  train_log.jsonl. R2 gate stays OPEN until a re-run beats R1 (0.381) on BOTH splits. No preference/RL.
- [pending] RTLForge R3 preference
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = training; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b (Qwen/Qwen2.5-Coder-7B-Instruct), float16 on T4.
- Verifier is the hard oracle. Real ladder: compiles<simulates<tests_passed (gated). synthesizes is a
  PARALLEL yosys(-sv, design-only) measurement, NOT above compiles(iverilog -g2012, design+TB); so
  synthesizes>compiles is definitional, not a bug. latches = penalty.
- Train/eval parity (R2e): SFT reuses bake.prompts.build_prompt + extract_rtl; completion_only_loss masks
  the prompt to -100 (R2e-5 verified); ```verilog-fenced target; greedy gen, max_new_tokens=1024.

## Open risks
- 2-epoch fix is a HYPOTHESIS until the Kaggle re-run grades out. Ordered fallbacks (D28): epochs->1, then
  LR 2e-4->1e-4, then corpus rebalance (D26, seq under-represented). train_log.jsonl now captures the loss.
- FLAG (out of scope): host test test_kernel_ruff_clean FAILING on ruff (E402/I001/E401) in
  sft/kaggle/kernel.py — uncommitted human WIP from R2e-2. R2e-6 committed the qlora_t4.yaml/train_qlora.py
  WIP (needed for the re-run) but LEFT kernel.py + metadata/build_and_push/requirements untouched.

## NEXT ACTION
Human Kaggle re-run with the 2-epoch config (see HUMAN ACTION). Then store the pulled artifacts under
sft/runs/r2e_7b_ep2/ (preds.jsonl, pip_freeze.txt, train_log.jsonl), grade offline in rtlforge-verifier:r0
`--split both`, and record per-split pass@1 vs R1 0.381. If it beats R1 on BOTH splits the R2 gate PASSES;
else apply the next D28 fallback.

## HUMAN ACTION  (do-this-now; the SFT re-run is human-only — this laptop has no CUDA)
1. `python sft/kaggle/preflight.py --strict` — must end "PREFLIGHT: OK" (train_rows: 501, contamination none).
2. Resolve the kernel.py ruff WIP first (commit as its own unit OR `git stash`), then
   `PUSH=1 bash sft/kaggle/build_and_push.sh` to upload dataset + kernel (SMOKE build line rewritten).
3. On Kaggle (dual-T4, internet on): run kernel with SMOKE=1, confirm "SMOKE OK"; then run WITHOUT SMOKE
   for the full 2-epoch QLoRA (~62 steps).
4. Download /kaggle/working preds.jsonl + pip_freeze.txt + train_log.jsonl into sft/runs/r2e_7b_ep2/.
5. Grade offline: `python sft/grade_preds.py --preds sft/runs/r2e_7b_ep2/preds.jsonl --split both` inside
   rtlforge-verifier:r0. Paste per-split pass@1 back to the planning chat.
(When no manual step is pending, this section reads: HUMAN ACTION: none.)

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
