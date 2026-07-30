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
- [DONE] RTLForge R2 SFT (Fork A / R2f) — CLOSED NEGATIVE (R2-CLOSE): pre-registered W4 FAIL; +3 net
  public = noise (McNemar p=0.68), real effect is redistribution (+10 both_fail fixes paid by -10),
  template memorization confirmed (probe 0.667 vs public 0.400). Adapter archived, weights .gitignored.
- [DONE] RTLForge R3-1 preference MACHINERY — pool (sft/pref/pool.py), pair builder (sft/pref/build_pairs.py),
  FROZEN stop rule (sft/eval/r3_verdict.py UNRUN), sampling kernel (sft/kaggle/kernel_r3.py), abstention probe
  (sft/eval/abstention_probe.py). NO training. Gate green (docker 19). RESULTS 2026-07-30.
- [DONE] RTLForge R3-2a candidate-ingest validator + BASELOSS parser (sft/pref/validate_candidates.py
  structural/strict; sft/kaggle/parse_baseloss.py; build_pairs structural() entry guard). MACHINERY only,
  NO real data written (no file at sft/data/r3_candidates.jsonl or r3_baseloss.json). Report-only
  diagnostics FROZEN pre-registration (D36). Gate green (docker 39). RESULTS 2026-07-30.
- [NEXT] RTLForge R3-2 candidate generation — HUMAN Kaggle run of kernel_r3 (see sft/kaggle/R3_RUN.md):
  sampled k=8 -> sft/data/r3_candidates.jsonl + the BASELOSS block. NO training in this step either.
  Landing zone now READY: when it lands, R3_RUN step 7 runs `--strict` validate + parse_baseloss first.
- [pending] RTLForge R3-3 — build pairs on REAL candidates (in-container), preference-train from BASE, grade, run r3_verdict.py
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = compute; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b, float16 on T4. Verifier is the hard oracle (hermetic R0).
- R3 INITIALIZES FROM BASE (Qwen/Qwen2.5-Coder-7B-Instruct), NOT the R2f adapter (a failed arm must not
  re-enter the pipeline; SFT-init R3 = future work, unrun). Decode SEPARATION: candidate generation is
  SAMPLED (k=8, temp 0.8, top_p 0.95, seed 20260729); the EVAL decode stays R1c greedy (do_sample=false,
  1024) and byte-identical — asserted by grade_r2f.assert_decode_parity + tests/test_r3_decode_separation.py.
- R3 pair composite score is LOCKED in DECISIONS D33 (lexicographic rung > synthesizes > no-latch); the
  <=35% templated_seq PAIR cap + pool provenance is D35; abstention is a SEPARATE parallel track (D34), never
  mixed into the primary pass@1.
- R3 STOP RULE is PRE-REGISTERED + FROZEN at sft/eval/r3_verdict.py (committed UNRUN, thresholds hardcoded,
  no CLI overrides): PASS = P1 (pub>0.381 AND McNemar exact p<0.05) AND P2 (base-passing breaks<=2) AND P3
  (held drop<=1); P4 (probe-public delta>=+0.20) FLAGS only. Baseline is R1 base 0.381; R2f's 0.400 is
  secondary context, never a criterion.
- R3 payload REUSES the R2f-2b machinery (not forked): r3_prompt_pool.jsonl added to the shared
  sft/kaggle/payload_manifest.json (14 files, pool_rows=350); kernel_r3 reuses kernel_r2f._preflight verbatim.
- Host tests run via `uv run --frozen pytest`; the verifier (yosys) is container-only, so candidate
  verification + build_pairs on REAL candidates runs INSIDE rtlforge-verifier:r0 (--network none).

## Open risks
- Pool skew: 77% of the sampling POOL is templated_seq, but the <=35% cap binds on PAIRS; watch the realized
  seq pair share on real candidates (build_pairs report `templated_seq_cap`).
- Memorization latent (templated_seq low-entropy families, R2f probe delta +0.267): r3_verdict P4 flags a
  probe-public delta >= +0.20; the BASELOSS piggyback (kernel_r3) tests the low-entropy explanation directly.
- No R3 number exists yet — the verdict is falsifiable but UNRUN. Machinery outputs (fixture/synthetic) are
  NOT results.

## NEXT ACTION
Human-run the R3 candidate-generation Kaggle job per sft/kaggle/R3_RUN.md: point kernel-metadata at
kernel_r3.py, push a NEW dataset VERSION (14-file payload incl. r3_prompt_pool.jsonl), CONFIRM the attached
version, SMOKE=1 first (expect the early `[preflight] payload OK` line), then the full run. Copy back
sft/data/r3_candidates.jsonl + the `=== BASELOSS_BEGIN/END ===` block + the preflight line. THEN, before
consuming anything (R3_RUN step 7): `python -m sft.pref.validate_candidates --candidates
sft/data/r3_candidates.jsonl --pool sft/data/r3_prompt_pool.jsonl --strict --out …` (expect exit 0, 350
prompts x k=8) and `python -m sft.kaggle.parse_baseloss --stdout <log> --out sft/data/r3_baseloss.json`.
Only then (R3-3, in the verifier container) `python -m sft.pref.build_pairs --seed 20260729 --candidates
sft/data/r3_candidates.jsonl --out sft/data/r3_pairs.jsonl` (build_pairs also self-guards via structural()).
R3 inits from BASE; the R2f adapter is excluded.

## HUMAN ACTION
Run the R3 candidate-generation Kaggle job (sft/kaggle/R3_RUN.md). It needs GPU T4 x2; the laptop has none.
Deliverables to copy back: sft/data/r3_candidates.jsonl, the BASELOSS sentinel block (stdout), the preflight
line. No training happens in this job.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
