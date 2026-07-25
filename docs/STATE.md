# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md (Claude Code auto-loads it every session) -> it reads this
file, does the work, then rewrites this file + appends docs/RESULTS.md + docs/DECISIONS.md and commits.
Resume PLANNING: paste this file + docs/ORCHESTRATOR.md. Resume CLAUDE CODE: just open it in the repo.
Consistency guard: scripts/check_state.py.
Updated: 2026-07-25
Phase: RTLForge R0 (hermetic verifier)

## Gates
- [DONE] Phase 0 setup
- [NEXT] RTLForge R0 verifier
- [pending] RTLForge R1 baseline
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
Build RTLForge R0: hermetic, network-free, hard-timeout evaluate(rtl, testbench) -> 5 signals,
dockerized (iverilog + yosys), unit-tested on the fixture matrix.
Exit gate: in-container `pytest rtlforge/tests/verifier/` green under `--network none`;
host `pytest` still green (verifier tests skip when tools absent).

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS or NEXT,
 and the Phase line must name that gate.)
