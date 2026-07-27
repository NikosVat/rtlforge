# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this file, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Resume PLANNING: paste this file +
docs/ORCHESTRATOR.md; resume CLAUDE CODE: open it in the repo. Guard: scripts/check_state.py.
Updated: 2026-07-27
Phase: RTLForge R2 (SFT)   (R2a-R2d DONE — R2e SFT run IN_PROGRESS: pipeline + CPU logic-smoke + offline grader GREEN; T4 run pending)

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (base = qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [IN_PROGRESS] RTLForge R2 SFT run (R2e)   (R2e-1 QLoRA pipeline+Kaggle staging BUILT, CPU logic-smoke
  green 5/5; R2e-2-pre DONE: kernel writes ONE gradeable preds.jsonl on both splits, sft/grade_preds.py
  scores it offline in the R0 verifier, hermetic docker gate green (pass@1==0.5 on the 2-problem fixture,
  1 passed 0.8s); R2e-2-pre2 DONE: preflight is a trustworthy pre-push gate — count sanity (rows!=split
  size, >=200) + contamination re-check (train task_id vs held|public ids, hard FAIL) reusing the
  grade_preds accessor; kernel imports sorted (ruff clean). host-green + gate green.
  R2e-2 = human T4 SMOKE=1 preflight + 7B run + offline grade to beat public pass@1=0.381)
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
- R2e local gate = CPU logic-smoke (quant OFF, 0.5B, 2 steps): validates format/parity/mask/fence/
  adapter/generate on py3.14+CPU. The 4-bit/T4 path is validated on Kaggle via kernel SMOKE=1 preflight,
  never on this laptop. trl 1.x/transformers 5.x need bf16=False + use_cpu on CPU; T4 keeps 8-bit optim.

## NEXT ACTION
R2e-2 (human-triggered): run `python sft/kaggle/preflight.py --strict` (structural + real-slug guard),
then PUSH=1 bash sft/kaggle/build_and_push.sh, run the kernel with SMOKE=1 first (T4 4-bit preflight on
the 0.5B — now also rehearses preds.jsonl on 2 of EACH split), then the full dual-T4 QLoRA on
sft/data/train.jsonl; pull /kaggle/working/preds.jsonl + pip_freeze.txt (the authoritative GPU lock),
and grade offline: `python sft/grade_preds.py --preds preds.jsonl --split both` inside
rtlforge-verifier:r0 for per-split pass@1 on held-out(12) AND public(155).
(Offline grader gate `bash scripts/unit_gate.sh` verified green this unit: 1 passed 0.8s.)
R2 exit gate: SFT'd per-split pass@1 must exceed R1 public pass@1=0.381 on BOTH splits, logged to
docs/RESULTS.md — no preference/RL before that SFT baseline is recorded.

## HUMAN ACTION
(Directive to the brain: whenever a human step is needed to move forward, render THIS section as a
compact, do-this-now guide — an ordered checklist with the exact commands and the expected result of
each — so the operator can act without reading any code. When nothing is pending, write: HUMAN ACTION: none.)

YES — the SFT training run is human-only (this laptop has no CUDA; it needs Kaggle's dual-T4). Do this
in order, from the repo root, then paste the per-split pass@1 back to the planning chat:
1. `python sft/kaggle/preflight.py --strict` — must end "PREFLIGHT: OK" (exit 0) and print
   "train_rows: 501" + "contamination: none". If it FAILs, fix the named item before pushing.
2. If the Kaggle owner slug in sft/kaggle/*-metadata.json is still a placeholder, set your real Kaggle
   username there, then `PUSH=1 bash sft/kaggle/build_and_push.sh` to upload the dataset + kernel.
3. On Kaggle (GPU=dual-T4, internet on): run the kernel with SMOKE=1 first (4-bit T4 preflight + a 2/split
   preds rehearsal), confirm "SMOKE OK", then run it again without SMOKE for the full QLoRA.
4. Download /kaggle/working/preds.jsonl and pip_freeze.txt into the repo.
5. Grade offline (no network): `python sft/grade_preds.py --preds preds.jsonl --split both` inside
   rtlforge-verifier:r0 — read per-split pass@1 for held-out(12) AND public(155).
(When no manual step is pending, this section reads: HUMAN ACTION: none.)

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS or NEXT, and the
 Phase line must name that gate.)
