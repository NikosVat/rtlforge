# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-28
Phase: RTLForge R2 (SFT) — R2e gate FAILED, diagnosing the regression (see sft/runs/r2e_7b/diagnosis.txt)

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [IN_PROGRESS] RTLForge R2 SFT run (R2e) — 7B QLoRA graded offline in rtlforge-verifier:r0:
  public pass@1=0.368, held pass@1=0.833. R2 EXIT GATE FAILED — both splits regressed vs R1
  (public 0.368<0.381; held 0.833<1.000). R2e-3 diagnosis: the loss is GENUINE WRONG LOGIC (84/155
  public designs compile+simulate but fail their testbench; parity 83/84 keep the reference interface),
  NOT the parser and NOT a grading bug. No preference/RL until an SFT run beats R1 on BOTH splits.
- [pending] RTLForge R3 preference
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = training; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b (Qwen/Qwen2.5-Coder-7B-Instruct), float16 on T4.
- Verifier is the hard oracle. Real ladder: compiles<simulates<tests_passed (gated). synthesizes is a
  PARALLEL measurement (yosys reads design-only, -sv) NOT a rung above compiles (iverilog reads
  design+TB, -g2012), so synthesizes>compiles is definitional, not a counting bug. latches = penalty.
- Train/eval parity (R2e): SFT reuses bake.prompts.build_prompt + extract_rtl; completions are
  ```verilog-fenced; greedy gen, max_new_tokens=1024. T4 path is fp16+sdpa+nf4 only.

## Open risks
- R2 regressed on BOTH splits; diagnosis points to capability/data (SFT recipe, corpus quality/coverage,
  decoding), not tooling. Corpus category skew (shift_registers=4 vs mux_decoder_encoder=104) is a prime
  suspect for the wrong-logic bucket (tests_fail is FSM/sequential-heavy) — audit per-category first.
- FLAG (out of R2e-3 scope): host test test_kernel_ruff_clean is FAILING on ruff (E402/I001/E401) in
  sft/kaggle/kernel.py due to uncommitted human debugging WIP from R2e-2. R2e-3 touched NO kernel files.

## NEXT ACTION
Act on the sft/runs/r2e_7b/diagnosis.txt verdict: the 7B SFT emits functionally WRONG RTL (84/155 public
tests_fail; 57 pass; 14 compile_fail; 0 simulate_fail), so treat R2 as a capability/data problem — audit
the SFT corpus by category and inspect the tests_fail designs (FSM/sequential-heavy), fix the SFT
recipe/data, RE-RUN R2e on Kaggle, and re-grade offline to BEAT R1 public pass@1=0.381 on BOTH splits
before any R3 preference work.

## HUMAN ACTION
The red host suite is caused by your own uncommitted R2e-2 kernel/training WIP, which R2e-3 deliberately
left untouched. To clear it:
1. Decide the fate of the uncommitted sft/kaggle/kernel.py (+ the R2e-2 training WIP: qlora_t4.yaml,
   train_qlora.py, build_and_push.sh, *-metadata.json, requirements-train.lock.txt, kernel.py.bak):
   either finish + commit them as their OWN unit and restore ruff-clean, or `git stash` them.
2. Re-run `uv run --frozen pytest -q` — test_kernel_ruff_clean must go green (test_state_is_compact is
   already fixed by this unit). Then report_back FLAGS returns to none.
(When no manual step is pending, this section reads: HUMAN ACTION: none.)

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
