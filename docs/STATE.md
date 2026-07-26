# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md (Claude Code auto-loads it every session) -> it reads this
file, does the work, then rewrites this file + appends docs/RESULTS.md + docs/DECISIONS.md and commits.
Resume PLANNING: paste this file + docs/ORCHESTRATOR.md. Resume CLAUDE CODE: just open it in the repo.
Consistency guard: scripts/check_state.py.
Updated: 2026-07-26
Phase: RTLForge R2 (SFT)   (R2a pipeline + R2b sampler + R2c corpus + R2d GRADED CORPUS DONE — SFT run next)

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (R1a harness + R1b runner + R1c graded bake-off; base = qwen2.5-coder-7b)
- [IN_PROGRESS] RTLForge R2 SFT   (R2a build_dataset + R2b sampler + R2c corpus + R2d graded corpus DONE, gates green; SFT training run next)
- [pending] RTLForge R3 preference
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB VRAM) = dev + RTL verifier + SpecGuard RAG. Kaggle free
  dual-T4 (32 GB) = model training. Colab = backup.
- Budget: $0 path. Training data self-generated + verifier-graded; no paid API required.
- Base model LOCKED (R1c): qwen2.5-coder-7b (Qwen/Qwen2.5-Coder-7B-Instruct), dtype float16 on
  T4. Won the bake-off on held-out pass@1 (1.000 vs 3b 0.917, 1.5b 0.333); no contamination
  (public gaps all negative — public is the harder split). See bake/runs/SELECTION.md.
- Verifier is the hard oracle. 5-signal ladder: compiles < simulates < tests_passed <
  synthesizes, and latches_inferred is a penalty.

## Open risks
- Verifier correctness gates every downstream number -> R0 tested on known-good AND known-bad
  fixtures + a timeout path.

## NEXT ACTION
SFT TRAINING RUN — the verifier-graded corpus now exists: sft/data/train.jsonl (501 kept
spec->RTL examples, flat schema {task_id, category, prompt, completion=extracted RTL, source=
"self-sft-r2", base_model_sha, verifier="r0"}) + sft/data/manifest.json, all 10 categories covered,
disjoint from held-out(12)+public(155) by id + 8-gram overlap 0. Next: LoRA/full SFT the locked base
(qwen2.5-coder-7b, float16) on train.jsonl on Kaggle dual-T4, then grade the checkpoint's per-split
pass@1 offline in rtlforge-verifier:r0 (eval.harness + bake.grade) and beat the R1 baseline (public
pass@1=0.381) on BOTH splits before any preference/RL work.
R2d is DONE: sft/build_corpus.py INVOKES sft.build_dataset.build_dataset (R2a core: grade->filter->
dedup->contam-guard) over artifacts/sft/raw_completions.jsonl (80 tasks x 16 samples = 1280 rows,
base Qwen2.5-Coder-7B-Instruct sha c03e6d35), storing each kept sample's EXTRACTED RTL. Drops:
verify_negative 359, duplicate 420, extract_fail 0, latch 0 -> kept 501 (sum=1280). Gates green:
tests/test_sft_corpus.py (host, 5 pass: schema/disjoint/manifest-consistency/coverage/idempotency),
tests/test_sft_corpus_references.py (docker: 502 pass — every kept row re-verified full ladder, no
latch), scripts/unit_gate.sh runs that reference gate offline.
R2c is DONE: eval/tasks/train.jsonl (80 authored spec->RTL tasks, jsonl = source of truth),
tests/test_train_corpus.py (host 6 pass), tests/test_train_corpus_references.py (docker 80 pass).
R2b is DONE: sft/sample_completions.py (DI generate_fn; reuses bake.prompts render+extract with a
runtime parity assert; greedy idx0 / nucleus idx1..n; seeds 1234+idx; float16; records full config
+ base_model_id/sha), sft/train_pool.py (resolve_train_pool re-tags split + guard_disjoint),
sft/kaggle_sample.py + sft/KAGGLE_SAMPLE.md (build-only), host-tested. Below is the standing R2
objective.

R2 — SFT the locked base (qwen2.5-coder-7b, float16) toward higher spec->RTL pass@1. The R1
baseline is recorded: held-out pass@1 7b=1.000 / 3b=0.917 / 1.5b=0.333; public (155 VerilogEval)
7b=0.381 / 3b=0.182 / 1.5b=0.200 (public is the improvement target — held-out is near-saturated
for 7b). Verifier-graded, self-generated SFT data; no paid API. Beat the R1 baseline public
pass@1=0.381 on held-out AND public splits, graded by the SAME offline harness (eval.harness +
bake.grade), before any preference/RL work.
Exit gate: SFT'd checkpoint's per-split pass@1 (graded offline in rtlforge-verifier:r0) exceeds
the R1 baseline and is logged to docs/RESULTS.md; no optimization tricks before the SFT baseline
is recorded.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS or NEXT,
 and the Phase line must name that gate.)
