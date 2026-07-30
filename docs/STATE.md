# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-30
Phase: RTLForge R3-2 candidate generation — HUMAN Kaggle run of kernel_r3 (sampled k=8); R3-1 machinery + R3-2a ingest validator/BASELOSS parser DONE

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [DONE] RTLForge R2 SFT run (R2e) — CONCLUDED INERT (3ep 0.368, 2ep 0.355 < base 0.381)
- [DONE] RTLForge R2 SFT (Fork A / R2f) — CLOSED NEGATIVE (R2-CLOSE): pre-reg W4 FAIL; +3 net public =
  noise (McNemar p=0.68), effect is redistribution (+10 both_fail paid by -10), template memorization
  confirmed (probe 0.667 vs public 0.400). Adapter archived, weights .gitignored.
- [DONE] RTLForge R3-1 preference MACHINERY — pool (pool.py), pair builder (build_pairs.py), FROZEN stop
  rule (r3_verdict.py UNRUN), sampling kernel (kernel_r3.py), abstention probe. NO training. docker 19.
- [DONE] RTLForge R3-2a candidate-ingest validator + BASELOSS parser — validate_candidates.py
  (structural/strict), parse_baseloss.py, build_pairs structural() entry guard. MACHINERY only, NO real
  data (no sft/data/r3_candidates.jsonl or r3_baseloss.json). Diagnostics FROZEN (D36). docker 39.
- [NEXT] RTLForge R3-2 candidate generation — HUMAN Kaggle run of kernel_r3 (see sft/kaggle/R3_RUN.md):
  sampled k=8 -> sft/data/r3_candidates.jsonl + BASELOSS block. NO training. Landing zone READY: on
  arrival, R3_RUN step 7 runs `--strict` validate + parse_baseloss BEFORE build_pairs.
- [pending] RTLForge R3-3 — build pairs on REAL candidates (in-container), preference-train from BASE, grade, r3_verdict.py
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = compute; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b, float16 on T4. Verifier is the hard oracle (hermetic R0).
- R3 INITIALIZES FROM BASE (Qwen2.5-Coder-7B-Instruct), NOT the R2f adapter (a failed arm must not re-enter;
  SFT-init R3 = future work). Decode SEPARATION: candidate gen SAMPLED (k=8, temp0.8, top_p0.95, seed
  20260729); EVAL decode stays R1c greedy (do_sample=false, 1024), byte-identical (test_r3_decode_separation);
  R3-2a re-asserts it at the DATA layer (seed band / exact seed / decode-param equality).
- R3 pair composite score LOCKED D33 (rung > synthesizes > no-latch); <=35% templated_seq PAIR cap + pool
  provenance D35; abstention a SEPARATE parallel track D34; R3-2a diagnostics FROZEN non-gating D36.
- R3 STOP RULE PRE-REGISTERED + FROZEN (r3_verdict.py, UNRUN, no CLI overrides): PASS = P1 (pub>0.381 AND
  McNemar p<0.05) AND P2 (base-passing breaks<=2) AND P3 (held drop<=1); P4 (probe delta>=+0.20) FLAGS only.
  Baseline R1 base 0.381; R2f's 0.400 is secondary context, never a criterion.
- R3 payload REUSES R2f-2b machinery (not forked): r3_prompt_pool.jsonl in the shared payload_manifest.json
  (14 files, pool_rows=350); kernel_r3 reuses kernel_r2f._preflight verbatim.
- Host tests via `uv run --frozen pytest`; the verifier (yosys) is container-only, so candidate verification
  + build_pairs on REAL candidates runs INSIDE rtlforge-verifier:r0 (--network none).

## Open risks
- Pool skew: 77% of the POOL is templated_seq but the <=35% cap binds on PAIRS; watch the realized seq pair
  share on real candidates (build_pairs `templated_seq_cap`; validator diversity-by-source is the readout).
- Memorization latent (templated_seq low-entropy, R2f probe delta +0.267): r3_verdict P4 flags probe delta
  >= +0.20; the BASELOSS piggyback tests the low-entropy explanation directly.
- No R3 number exists yet — verdict falsifiable but UNRUN. Machinery outputs (fixture/synthetic) are NOT results.

## NEXT ACTION
Human-run the R3 candidate-generation Kaggle job (sft/kaggle/R3_RUN.md; needs GPU T4 x2, laptop has none):
point kernel-metadata at kernel_r3.py, push a NEW dataset VERSION (14-file payload incl. r3_prompt_pool.jsonl),
CONFIRM the attached version, SMOKE=1 first (expect `[preflight] payload OK`), then the full run. Copy back
sft/data/r3_candidates.jsonl + the `=== BASELOSS_BEGIN/END ===` block + the preflight line. THEN (R3_RUN step
7) `python -m sft.pref.validate_candidates --candidates … --pool sft/data/r3_prompt_pool.jsonl --strict --out …`
(expect exit 0, 350 prompts x k=8) and `python -m sft.kaggle.parse_baseloss --stdout <log> --out
sft/data/r3_baseloss.json`. Only then (R3-3, in the verifier container) build_pairs on the real candidates.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
