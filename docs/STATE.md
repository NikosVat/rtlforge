# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md (Claude Code auto-loads it every session) -> it reads this
file, does the work, then rewrites this file + appends docs/RESULTS.md + docs/DECISIONS.md and commits.
Resume PLANNING: paste this file + docs/ORCHESTRATOR.md. Resume CLAUDE CODE: just open it in the repo.
Consistency guard: scripts/check_state.py.
Updated: 2026-07-25
Phase: RTLForge R1 (baseline bake-off)   (R1a harness DONE, R1b bake-off next)

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [IN_PROGRESS] RTLForge R1 baseline   (R1a eval harness + task sets done; R1b = bake-off)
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
R1b — run the baseline bake-off using the R1a harness. The eval harness + task sets are now
built and validated (eval/harness.py grade_problem + metrics; eval/tasks/public.jsonl = 155
VerilogEval spec-to-rtl, held_out.jsonl = 12 original probes; every reference grades clean
offline). Next: generate RTL for each held-out problem from small DENSE Qwen-Coder variants,
grade with grade_problem() (functional_pass / synth_clean / abstention), and record per-variant
pass@1, overall_pass, coverage, synth_clean_rate, latch_rate.
Exit gate: reproducible per-variant scores logged to docs/RESULTS.md; one variant chosen in
docs/DECISIONS.md; no optimization before the baseline is recorded.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS or NEXT,
 and the Phase line must name that gate.)
