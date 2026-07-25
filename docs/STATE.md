# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md (Claude Code auto-loads it every session) -> it reads this
file, does the work, then rewrites this file + appends docs/RESULTS.md + docs/DECISIONS.md and commits.
Resume PLANNING: paste this file + docs/ORCHESTRATOR.md. Resume CLAUDE CODE: just open it in the repo.
Consistency guard: scripts/check_state.py.
Updated: 2026-07-26
Phase: RTLForge R1 (baseline bake-off)   (R1a harness DONE, R1b runner DONE, R1c run next)

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [IN_PROGRESS] RTLForge R1 baseline   (R1a harness + R1b bake-off runner done; R1c = run it on Kaggle)
- [pending] RTLForge R2 SFT
- [pending] RTLForge R3 preference
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB VRAM) = dev + RTL verifier + SpecGuard RAG. Kaggle free
  dual-T4 (32 GB) = model training. Colab = backup.
- Budget: $0 path. Training data self-generated + verifier-graded; no paid API required.
- Base model: small DENSE Qwen-Coder; exact variant chosen at R1 via a baseline bake-off.
- Verifier is the hard oracle. 5-signal ladder: compiles < simulates < tests_passed <
  synthesizes, and latches_inferred is a penalty.

## Open risks
- Verifier correctness gates every downstream number -> R0 tested on known-good AND known-bad
  fixtures + a timeout path.

## NEXT ACTION
R1c — RUN the bake-off on Kaggle dual-T4. The runner is built and pipeline-proven on a stub
(bake/: models.py pinned Qwen ids + float16, prompts.build_prompt/extract_rtl, gen.run_generation
with an INJECTED generate_fn + lazy build_vllm_generate_fn, grade.grade_file -> per-split
summary.json, leaderboard.build_leaderboard with a >0.15 public-vs-held gap flag). Tests green
host + offline docker; DoD met (no vllm/torch at import).
Next: on Kaggle, `python -m bake.gen --model <key> --tasks eval/tasks/public.jsonl,eval/tasks/held_out.jsonl
--out runs/<model>` for each Qwen-Coder variant (float16, greedy), then bake.grade.grade_file to
produce summary.json, then bake.leaderboard over the three summaries.
Exit gate: reproducible per-variant pass@1/overall/coverage/synth_clean/latch (public + held_out)
logged to docs/RESULTS.md; one variant chosen in docs/DECISIONS.md; no optimization before the
baseline is recorded.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS or NEXT,
 and the Phase line must name that gate.)
