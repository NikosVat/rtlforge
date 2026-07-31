# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-31
Phase: RTLForge R3-2 candidate generation — HUMAN Kaggle run of kernel_r3 (sampled k=8); R3-1 machinery + R3-2a ingest validator + R3-2c budget/shard hardening DONE

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [DONE] RTLForge R2 SFT run (R2e) — CONCLUDED INERT (3ep 0.368, 2ep 0.355 < base 0.381)
- [DONE] RTLForge R2 SFT (Fork A / R2f) — CLOSED NEGATIVE (R2-CLOSE): pre-reg W4 FAIL; +3 net public =
  noise (McNemar p=0.68); redistribution (+10/-10); template memorization confirmed. Adapter archived.
- [DONE] RTLForge R3-1 preference MACHINERY — pool (pool.py), pair builder (build_pairs.py), FROZEN stop
  rule (r3_verdict.py UNRUN), sampling kernel (kernel_r3.py), abstention probe. NO training. docker 19.
- [DONE] RTLForge R3-2a validator + BASELOSS parser + wrong-kernel guard — validate_candidates.py
  (structural/strict), parse_baseloss.py (rejects an R2f log), build_pairs guard, kernel-identity sentinel.
- [DONE] RTLForge R3-2c fail-cheap hardening — kernel_r3 throughput probe + 9.0h budget ABORT (D37),
  resumable flushed writes, SHARD=i/N + merge_candidates.py, fixture quarantine (r3_pairs -> tests/out).
  MACHINERY only, NO real data. host 187 green; offline docker gate (11 files).
- [NEXT] RTLForge R3-2 candidate generation — HUMAN Kaggle run of kernel_r3 (sft/kaggle/R3_RUN.md):
  sampled k=8 -> sft/data/r3_candidates.jsonl + BASELOSS block. SMOKE MANDATORY: three PASS lines
  ([kernel] R3-2, [preflight] OK, [budget] verdict=OK) before the full/sharded run.
- [pending] RTLForge R3-3 — build pairs on REAL candidates (in-container), preference-train from BASE, grade, r3_verdict.py
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = compute; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b, float16 on T4. Verifier is the hard oracle (hermetic R0).
- R3 INITIALIZES FROM BASE (Qwen2.5-Coder-7B-Instruct), NOT the R2f adapter. Decode SEPARATION: candidate
  gen SAMPLED (k=8, temp0.8, top_p0.95, seed 20260729, per-cand seed +idx POSITION-INDEPENDENT); EVAL
  decode stays R1c greedy (do_sample=false, 1024), byte-identical (test_r3_decode_separation).
- R3 pair composite score LOCKED D33 (rung>synthesizes>no-latch); <=35% templated_seq PAIR cap + pool
  provenance D35; abstention a SEPARATE track D34; R3-2a diagnostics FROZEN non-gating D36.
- R3 runtime budget PRE-REG D37: GEN_BUDGET_HOURS=9.0, PROBE_CANDIDATES=16; the probe aborts a doomed run.
- R3 STOP RULE PRE-REGISTERED + FROZEN (r3_verdict.py, UNRUN): PASS = P1 (pub>0.381 AND McNemar p<0.05)
  AND P2 (base-passing breaks<=2) AND P3 (held drop<=1); P4 (probe delta>=+0.20) FLAGS only. Baseline 0.381.
- R3 payload REUSES R2f-2b machinery: r3_prompt_pool.jsonl in shared payload_manifest.json (14 files, 350).
- Host tests via `uv run --frozen pytest`; verifier (yosys) container-only, so candidate verify + build_pairs
  on REAL candidates runs INSIDE rtlforge-verifier:r0 (--network none).

## Open risks
- DTYPE/QUANT CONFOUND (D38, AWAITING APPROVAL): R1c 0.381 loaded the base float16 UNQUANTIZED; kernel_r3 +
  the future R3-3 eval load 4-bit NF4. assert_decode_parity checks decode kwargs only, not load dtype/quant.
  Could make a P1 win/loss a quant artifact — resolve (grade R3 float16, or re-baseline 4-bit) before R3-3.
- Pool skew: 77% of POOL is templated_seq but the <=35% cap binds on PAIRS; watch realized seq pair share.
- Memorization latent (templated_seq low-entropy, R2f probe delta +0.267): r3_verdict P4 flags >=+0.20; the
  BASELOSS piggyback tests the low-entropy explanation directly.
- No R3 number exists yet — verdict falsifiable but UNRUN. Machinery outputs (fixture/synthetic) are NOT results.

## NEXT ACTION
Run the R3 candidate job on Kaggle with kernel_r3 (R3_RUN.md; GPU T4x2; laptop has none). SMOKE=1 is
MANDATORY — require three lines in order: `[kernel] unit=R3-2 script=kernel_r3.py`, `[preflight] payload
OK`, `[budget] ... verdict=OK`. If [budget] says ABORT, run the SHARDED path (SHARD=i/N sessions ->
r3_candidates.part<i>of<N>.jsonl -> merge_candidates --parts -> sft/data/r3_candidates.jsonl). Copy back
r3_candidates.jsonl + the BASELOSS block; then (step 7) validate_candidates --strict + parse_baseloss
(auto-rejects an R2f log) BEFORE build_pairs. Decide D38 (dtype confound) before the R3-3 grade.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
