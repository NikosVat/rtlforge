# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-28
Phase: RTLForge R2 (SFT) — CONCLUDED INERT; DECISION PENDING (fork A: one more SFT corpus-iter | B: advance to R3)

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [DONE] RTLForge R2 SFT run (R2e) — CONCLUDED INERT: did NOT beat R1 0.381 (3ep 0.368, 2ep 0.355; net -2
  vs base, labels clean, masking PASS, overfitting falsified). Documented negative result, not a passing baseline.
- [NEXT] RTLForge R2 decision fork (R2e-8) — operator picks A (R2f sequential-corpus SFT) or B (advance to R3)
- [pending] RTLForge R3 preference   (becomes the active gate iff operator picks B)
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = training; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b (Qwen/Qwen2.5-Coder-7B-Instruct), float16 on T4.
- Verifier is the hard oracle. Ladder: compiles<simulates<tests_passed (gated); synthesizes is a PARALLEL
  yosys(-sv, design-only) signal, not above compiles. latches = penalty.
- R2e SFT is INERT (imitation of 501 verifier-passed traces did not beat base). Loss logging now via stdout
  sentinels (=== TRAIN_LOG_BEGIN/END ===), after train_log.jsonl was lost to Kaggle fs twice. See RESULTS
  "R2e SFT — FINAL VERDICT" + DECISIONS D30; provenance in sft/runs/r2e_7b/ and sft/runs/r2e_7b_ep2/.

## Open risks
- The 91 both_fail problems (67% sequential: fsm 33, edge 17, counters 9, shift 7) are a SHARED ceiling —
  base itself can't do them, so option A must ADD genuine capability, not re-weight; success is not assured.
- FLAG (out of scope): host test test_kernel_ruff_clean FAILING on ruff (E402/I001/E401) in
  sft/kaggle/kernel.py — uncommitted human WIP from R2e-2. No R2e-3..8 unit touched kernel.py.

## NEXT ACTION
DECISION PENDING — operator picks one fork; each first step below is self-contained.
A) ONE targeted sequential-corpus SFT iteration. First step: generate verifier-filtered sequential/FSM
   examples (target fsm/edge/counters/shift to rebalance the corpus toward the 67% both_fail mass), rebuild
   train.jsonl, retrain 2ep capturing the stdout loss curve, and re-grade offline vs 0.381 on both splits.
B) Advance to R3 preference (accept the inert-SFT negative result). First step: construct preference pairs
   from the verifier ladder (compiles<simulates<tests<synth) on generated candidates — the grounding signal
   enters as PREFERENCE, not imitation. (On pick B, set the R3 gate to NEXT.)

## HUMAN ACTION
Do-this-now — exactly ONE decision:
Decide the R2 fork: reply 'A' (one more SFT corpus iteration on sequential logic) or 'B' (accept the
inert-SFT result, advance to R3 preference). Paste your choice into a FRESH planning chat along with this
STATE.md. Everything else — all R2e artifacts, provenance, and the loss-logging fix — is already committed;
the only other pending manual item is the kernel.py ruff WIP (commit-as-own-unit or `git stash`), which does
not block the decision.
(When no manual step is pending, this section reads: HUMAN ACTION: none.)

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
