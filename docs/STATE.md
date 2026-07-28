# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-28
Phase: RTLForge R2 (SFT) — R2e gate FAILED, root-caused to CATEGORY SKEW; next = corpus rebalance (R2f)

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [IN_PROGRESS] RTLForge R2 SFT run (R2e) — 7B QLoRA graded offline: public 0.368, held 0.833. R2 EXIT
  GATE FAILED (both regressed vs R1). R2e-3: loss = genuine wrong logic (84/155 public tests_fail),
  not parser/grading. R2e-4 corpus audit: labels CLEAN (501/501 pass own tests), ZERO duplication;
  cause = CATEGORY SKEW — sequential is 28% of train completions but 64% of public failures, and SFT
  degraded the over-trained comb cats (mux_decoder_encoder n=104: -0.11 vs R1). No preference/RL yet.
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
- Train/eval parity (R2e): SFT reuses bake.prompts.build_prompt + extract_rtl; completions are
  ```verilog-fenced; greedy gen, max_new_tokens=1024. T4 path is fp16+sdpa+nf4 only.

## Open risks
- CATEGORY SKEW is the confirmed R2 regression cause (R2e-4). Corpus is comb-heavy
  (mux_decoder_encoder=104, shift_registers=4); sequential/FSM under-represented where eval fails most
  (fsm 28-train/36-public pass 0.08; shift 4-train/10-public pass 0.20). Rebalance BEFORE re-training.
- FLAG (out of R2e-3/-4 scope): host test test_kernel_ruff_clean is FAILING on ruff (E402/I001/E401) in
  sft/kaggle/kernel.py due to uncommitted human debugging WIP from R2e-2. R2e-3/-4 touched NO kernel files.

## NEXT ACTION
R2f — corpus rebalance (data unit, per DECISIONS D26; still NO training this step): raise distinct
sequential/FSM coverage (fsm, shift_registers, counters, edge_pulse_datapath) with more problems +
verifier-graded samples, CAP the mux_decoder_encoder over-weight, re-generate + re-verify to a rebalanced
train.jsonl (labels stay verifier-clean), THEN re-run R2e on Kaggle and re-grade offline in
rtlforge-verifier:r0 to BEAT R1 public pass@1=0.381 on BOTH splits before any R3 preference work.

## HUMAN ACTION
The red host suite is your own uncommitted R2e-2 kernel/training WIP, which R2e-3/-4 left untouched. To
clear it:
1. Decide the fate of the uncommitted sft/kaggle/kernel.py (+ the R2e-2 training WIP: qlora_t4.yaml,
   train_qlora.py, build_and_push.sh, *-metadata.json, requirements-train.lock.txt, kernel.py.bak):
   either finish + commit them as their OWN unit and restore ruff-clean, or `git stash` them.
2. Re-run `uv run --frozen pytest -q` — test_kernel_ruff_clean must go green. Then report_back FLAGS
   returns to none. (test_state_is_compact was already fixed in R2e-3.)
(When no manual step is pending, this section reads: HUMAN ACTION: none.)

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
