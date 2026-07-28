# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-28
Phase: RTLForge R2 (SFT) — overfitting FALSIFIED; corpus-rebalance is the PRIMARY lever; R2 gate OPEN

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [IN_PROGRESS] RTLForge R2 SFT run (R2e) — epochs axis EXHAUSTED: base 0.381 > 3ep 0.368 > 2ep 0.355
  (monotonic -> overfitting FALSIFIED, R2e-7). Base-vs-SFT diff: only net -2 (7 reg / 5 gain), NO harmful
  style; the ceiling is the 91 both_fail problems (67% sequential: fsm 33, edge 17, counters 9, shift 7)
  NEITHER model solves. Fix = ADD sequential/FSM capability to the corpus. R2 gate OPEN until >R1 on both.
- [pending] RTLForge R3 preference
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = training; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b (Qwen/Qwen2.5-Coder-7B-Instruct), float16 on T4.
- Verifier is the hard oracle. Real ladder: compiles<simulates<tests_passed (gated); synthesizes is a
  PARALLEL yosys(-sv, design-only) signal, not above compiles. latches = penalty.
- Train/eval parity (R2e): SFT reuses bake.prompts.build_prompt + extract_rtl; completion_only_loss masks
  prompt to -100 (R2e-5); greedy gen, max_new_tokens=1024. Loss trajectory now on stdout sentinels (R2e-7).

## Open risks
- SFT on the CURRENT corpus is uniformly below base (both epoch settings). The lever is corpus COMPOSITION
  (D29), not more training. Risk: the 91-problem both_fail tail is the shared hard ceiling — base itself
  can't do it, so SFT must genuinely ADD capability, not just re-weight. Verify each new run captures the
  stdout TRAIN_LOG sentinels (train_log.jsonl has now been lost 3x).
- FLAG (out of scope): host test test_kernel_ruff_clean FAILING on ruff (E402/I001/E401) in
  sft/kaggle/kernel.py — uncommitted human WIP from R2e-2. R2e-7 touched NO kernel files.

## NEXT ACTION
R2f — corpus rebalance targeting the both_fail sequential/FSM tail named in sft/runs/r2e_7b/output_diff.txt:
add DISTINCT sequential problems (fsm, edge_pulse_datapath, counters, shift_registers) to the training pool
and rejection-sample + verifier-filter more completions for them; CAP mux_decoder_encoder (104); rebuild
train.jsonl (labels stay 501/501-clean); re-run R2e (2 epochs), CAPTURE the stdout TRAIN_LOG, and re-grade
offline in rtlforge-verifier:r0 --split both to beat R1 0.381 on BOTH splits. Then the R2 gate can pass.

## HUMAN ACTION
1. Kernel WIP still blocks the host suite: commit sft/kaggle/kernel.py (+ metadata/build_and_push/
   requirements) as its own unit and restore ruff-clean, OR `git stash` them, so test_kernel_ruff_clean
   goes green. (qlora_t4.yaml + train_qlora.py WIP were committed in R2e-6/-7.)
2. The R2f corpus GENERATION step (rejection sampling new sequential problems) needs the GPU — that is the
   Kaggle/human step once the new problems are authored; then re-run + pull preds + pip_freeze + the stdout
   TRAIN_LOG into sft/runs/<next>/ and grade offline.
(When no manual step is pending, this section reads: HUMAN ACTION: none.)

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
