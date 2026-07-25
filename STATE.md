# STATE — grounded-hw-llm   (paste THIS whole file into the orchestrator chat to resume planning)

## Position
- Phase: RTLForge R0 (hermetic verifier) — NOT yet built
- Last reported result: Phase 0 gate PASSED (12 tests green, ruff clean, uv.lock committed;
  Kaggle + HuggingFace + W&B accounts created)

## Gate status
- Phase 0 setup ........... DONE
- RTLForge R0 verifier .... NEXT (build now)
- RTLForge R1 baseline .... pending
- RTLForge R2 SFT ......... pending
- RTLForge R3 preference .. pending
- RTLForge R4 release ..... pending
- SpecGuard S0-S4 ......... pending
- Paper .................. pending

## Locked decisions (rationale in docs/DECISIONS.md)
- Monorepo. Laptop (RTX 3060, 6 GB VRAM) = dev + RTL verifier + SpecGuard RAG. Kaggle free
  dual-T4 (32 GB) = model training. Colab = backup.
- Budget: $0 path. Training data self-generated + verifier-graded; no paid API required.
- Base model: small DENSE Qwen-Coder; exact variant chosen at R1 via a baseline bake-off.
- Verifier is the hard oracle. 5-signal ladder: compiles < simulates < tests_passed 
  synthesizes, and latches_inferred is a penalty.

## Open risks
- Verifier correctness gates every downstream number -> R0 tested on known-good AND known-bad
  fixtures + a timeout path.

## NEXT ACTION
- Build RTLForge R0: hermetic, network-free, hard-timeout evaluate(rtl, testbench) -> 5 signals,
  dockerized (iverilog + yosys), unit-tested on the fixture matrix.
- Exit gate: in-container `pytest tests/verifier/` green under `--network none`; host `pytest`
  still green (verifier tests skip when tools absent).
- To resume planning: paste this file to the orchestrator chat; it will re-emit the R0 build prompt.
