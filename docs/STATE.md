# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this file, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Resume PLANNING: paste this file +
docs/ORCHESTRATOR.md; resume CLAUDE CODE: open it in the repo. Guard: scripts/check_state.py.
Updated: 2026-07-26
Phase: RTLForge R2 (SFT)   (R2a-R2d DONE — R2e SFT run IN_PROGRESS: pipeline built, smoke gate pending)

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (base = qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [IN_PROGRESS] RTLForge R2 SFT run (R2e)   (R2e-1 QLoRA pipeline+Kaggle staging BUILT; smoke gate
  blocked on host env; R2e-2 = human-triggered 7B run + offline grade to beat public pass@1=0.381)
- [pending] RTLForge R3 preference
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier + SpecGuard RAG; Kaggle free dual-T4 (32 GB)
  = training; Colab = backup. Budget $0: training data self-generated + verifier-graded, no paid API.
- Base model LOCKED (R1c): qwen2.5-coder-7b (Qwen/Qwen2.5-Coder-7B-Instruct), float16 on T4.
- Verifier is the hard oracle. Ladder: compiles < simulates < tests_passed < synthesizes;
  latches_inferred is a penalty.
- Train/eval parity (R2e): SFT REUSES bake.prompts.build_prompt + extract_rtl (R1's builder/parser);
  SFT completions are ```verilog-fenced so the tuned model emits what extract_rtl can parse; greedy
  gen, max_new_tokens=1024. T4 path is fp16+sdpa+nf4 only (no bf16, no flash-attn).

## Open risks
- Verifier correctness gates every downstream number -> R0 tested on good AND bad fixtures + timeout.
- Corpus category skew: shift_registers=4 vs mux_decoder_encoder=104. Watch per-category SFT gains
  when grading R2e; note only, do not fix here.
- R2e smoke gate cannot run on THIS laptop: host python is 3.14 (PyPI torch is CPU-only) with no CUDA
  torch to inherit, and Windows venv uses Scripts/ not bin/ (the spec's unit_gate.sh path). The gate
  must run on a CUDA GPU host (WSL/Linux, or Kaggle). Pipeline itself is authored + py_compile-clean.

## NEXT ACTION
R2e-1 close-out: run `bash scripts/unit_gate.sh` on a CUDA GPU host (WSL/Linux with the laptop's
torch, or a Kaggle scratch kernel) so the tiny-model smoke train+parity+EOS/mask asserts pass, then
capture `pip freeze | grep -Ei 'transformers|trl|peft|accelerate|bitsandbytes|datasets'` ->
sft/requirements-train.lock.txt and re-run sft/kaggle/build_and_push.sh to bundle the lock.
Then R2e-2 (human): push the dataset+kernel, run the dual-T4 QLoRA on sft/data/train.jsonl, pull the
adapter, and grade preds offline in rtlforge-verifier:r0 on held-out(12) AND public(155).
R2 exit gate: SFT'd per-split pass@1 must exceed R1 public pass@1=0.381 on BOTH splits, logged to
docs/RESULTS.md — no preference/RL before that SFT baseline is recorded.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS or NEXT, and the
 Phase line must name that gate.)
