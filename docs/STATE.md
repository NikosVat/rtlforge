# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this file, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Resume PLANNING: paste this file +
docs/ORCHESTRATOR.md; resume CLAUDE CODE: open it in the repo. Guard: scripts/check_state.py.
Updated: 2026-07-26
Phase: RTLForge R2 (SFT)   (R2a-R2d DONE — R2e SFT training run NEXT)

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (R1a harness + R1b runner + R1c graded bake-off; base = qwen2.5-coder-7b)
- [DONE] RTLForge R2 SFT data   (R2a build_dataset + R2b sampler + R2c corpus + R2d graded corpus: 501 kept, gates green)
- [NEXT] RTLForge R2 SFT run (R2e)   (train sft/data/train.jsonl on dual-T4; grade offline; beat public pass@1=0.381)
- [pending] RTLForge R3 preference
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier + SpecGuard RAG; Kaggle free dual-T4 (32 GB)
  = training; Colab = backup. Budget $0: training data self-generated + verifier-graded, no paid API.
- Base model LOCKED (R1c): qwen2.5-coder-7b (Qwen/Qwen2.5-Coder-7B-Instruct), float16 on T4. Won the
  bake-off on held-out pass@1 (1.000 vs 3b 0.917, 1.5b 0.333); no contamination. See bake/runs/SELECTION.md.
- Verifier is the hard oracle. Ladder: compiles < simulates < tests_passed < synthesizes;
  latches_inferred is a penalty.

## Open risks
- Verifier correctness gates every downstream number -> R0 tested on known-good AND known-bad fixtures + a timeout path.
- Corpus category skew: shift_registers=4 kept vs mux_decoder_encoder=104. Watch for uneven per-category
  SFT gains when grading R2e; note only, do not fix here.

## NEXT ACTION
R2e — SFT the locked base (qwen2.5-coder-7b, float16) on sft/data/train.jsonl (501 verifier-graded,
overlap-guarded examples; manifest sft/data/manifest.json) via QLoRA on Kaggle dual-T4; pull the
checkpoint back and grade it offline with eval.harness + bake.grade under rtlforge-verifier:r0 on
held-out(12) AND public(155).
R2 exit gate: the SFT'd checkpoint's per-split pass@1 (graded offline in rtlforge-verifier:r0) must
exceed the R1 baseline public pass@1=0.381 on BOTH splits and be logged to docs/RESULTS.md — no
preference/RL or optimization tricks before that SFT baseline is recorded.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS or NEXT, and the
 Phase line must name that gate.)
