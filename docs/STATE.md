# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-29
Phase: RTLForge R2 SFT (Fork A) — R2f programmatic sequential corpus; R2f-1 gate AUDITED (R2f-1b: re-verify proven real + falsifiable), R2f-2 rebuild+retrain NEXT

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [DONE] RTLForge R2 SFT run (R2e) — CONCLUDED INERT (3ep 0.368, 2ep 0.355 < base 0.381; not a passing baseline)
- [DONE] RTLForge R2 decision fork (R2e-8) — operator picked A (programmatic sequential-corpus SFT iteration)
- [DONE] RTLForge R2f-1 programmatic sequential corpus — sft/gen/seqgen.py + 300-item verifier-admitted pool
- [DONE] RTLForge R2f-1b gate audit — re-verify is REAL (120 real iverilog/vvp/yosys subprocs for the 40-sample;
  full pool 300/300 re-verified from scratch in-container) and now FALSIFIABLE (ignore-recorded-fields /
  negative-controls / hard-timeout / hermetic tests). 1.73s explained: tiny designs, yosys ~13ms median.
- [NEXT] RTLForge R2 corpus-rebuild + retrain (R2f-2) — merge r2f_seq_pool into train.jsonl, retrain 2ep, re-grade
- [pending] RTLForge R3 preference   (only if Fork A also fails to beat 0.381)
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = training; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b (Qwen/Qwen2.5-Coder-7B-Instruct), float16 on T4.
- Verifier is the hard oracle. Ladder: compiles<simulates<tests_passed (gated); synthesizes is a PARALLEL
  yosys(-sv, design-only) signal; latches = penalty. Hermetic: docker rtlforge-verifier:r0, --network none.
- R2f corpus is PROGRAM-GENERATED, NOT model-sampled (the 91 both_fail are a shared base ceiling; imitating
  more traces cannot add capability). Goldens come from parameterized templates and enter the pool only if the
  hermetic verifier passes them (tests_passed + latches=0 + synthesizes) AND a mutated golden FAILS the TB.

## Open risks
- The 91 both_fail problems (67% sequential: fsm 33, edge 17, counters 9, shift 7) are a SHARED ceiling —
  base itself can't do them, so Fork A must ADD genuine capability; success is not assured until R2f-2 grades.
- R2f-2 will need a HUMAN Kaggle GPU retrain (host has no GPU); build the merged train.jsonl first, then hand off.

## NEXT ACTION
R2f-2 — rebuild train.jsonl and retrain. First step: concatenate sft/data/r2f_seq_pool.jsonl (300 programmatic
verified items: fsm 140 / edge 70 / counters 50 / shift 40) with the existing R2 corpus into a new train.jsonl
(re-run the overlap/dedup guard on the union; keep the R2 schema), then hand off to a human Kaggle 2-epoch
retrain capturing the stdout loss curve, and re-grade offline in rtlforge-verifier:r0 vs 0.381 on BOTH splits.
The pool + report (sft/data/r2f_seq_pool.jsonl, .report.json) and generator (sft/gen/seqgen.py) are committed;
determinism is byte-exact and the decisive gate (scripts/unit_gate.sh) now re-verifies a 40-item sample offline
AND proves that re-verify is falsifiable (poisoned-record / negative-control / hard-timeout tests). R2f-1b
confirmed 300/300 re-verify clean (sft/data/r2f_reverify_audit.json), so the pool enters R2f-2 UNCHANGED.

## HUMAN ACTION
HUMAN ACTION: none. (R2f-1 is host-only and fully committed. The Kaggle GPU retrain is deferred to R2f-2,
which first rebuilds the merged train.jsonl; that unit will surface the Kaggle hand-off when the dataset is ready.)

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
