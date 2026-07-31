# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-31
Phase: RTLForge R3-2d baseline job — HUMAN Kaggle run of kernel_r3_baseline (dtype-matched base, EVAL ONLY); R3-2a/2c machinery + load-config guard + verdict amendment DONE

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000 — FLOAT16)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [DONE] RTLForge R2 SFT run (R2e) — CONCLUDED INERT (3ep 0.368, 2ep 0.355 < base 0.381)
- [DONE] RTLForge R2 SFT (Fork A / R2f) — CLOSED NEGATIVE (R2-CLOSE): pre-reg W4 FAIL; +3 net public =
  noise (McNemar p=0.68); template memorization confirmed. NOTE: that public comparison was
  CROSS-DTYPE; within-dtype recompute is committed UNRUN (r2f_recompare.py). R2-CLOSE stands.
- [DONE] RTLForge R3-1 preference MACHINERY — pool, build_pairs, FROZEN stop rule (r3_verdict UNRUN),
  sampling kernel kernel_r3, abstention probe. NO training.
- [DONE] RTLForge R3-2a/2c ingest + fail-cheap — validate_candidates, parse_baseloss, wrong-kernel
  sentinel, budget probe + 9.0h ABORT (D37), SHARD=i/N + merge_candidates, fixture quarantine.
- [DONE] RTLForge R3-2d load-config confound RESOLVED (mechanism) — load_config is a first-class
  recorded+asserted field (kernel_r3 sidecar meta; grade_r2f.assert_load_parity); verdict referent
  amended to a MEASURED same-load baseline BEFORE any R3 number exists (D39); seed derivation
  settled by code (D40); kernel_r3_baseline.py + r2f_recompare.py committed UNRUN.
- [NEXT] RTLForge R3-2d baseline JOB — HUMAN Kaggle run of kernel_r3_baseline (R3_RUN.md JOB 0;
  GPU T4x2): leg A 4-bit NF4 held+public+probe (197), then leg B float16 public (155). EVAL ONLY.
  -> sft/data/r3_baseline_preds.jsonl -> grade offline = the verdict's new baseline referent.
- [pending] RTLForge R3-2 candidate generation — kernel_r3 sampled k=8 (runs AFTER the baseline lands)
- [pending] RTLForge R3-3 — build pairs on REAL candidates, preference-train from BASE, grade, r3_verdict
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = compute; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b. Verifier is the hard oracle (hermetic R0).
- LOAD CONFIG IS A MEASURED VARIABLE, NOT AN ASSUMPTION (D38/D39): R1c's 0.381/1.000 were float16
  UNQUANTIZED; R3 runs 4-bit NF4. Every generation artifact records load_config and parity is
  ASSERTED; comparing pass@1 across load configs is refused, non-zero.
- R3 INITIALIZES FROM BASE, NOT the R2f adapter. Decode SEPARATION: candidate gen SAMPLED (k=8,
  temp0.8, top_p0.95, seed 20260729, per-cand seed = SAMPLING_SEED+candidate_idx, POSITION-
  INDEPENDENT, prompt_id NOT an input — D40); EVAL decode stays R1c greedy (do_sample=false, 1024).
- R3 pair composite LOCKED D33; <=35% templated_seq PAIR cap D35; abstention separate D34;
  R3-2a diagnostics FROZEN non-gating D36; runtime budget PRE-REG D37 (9.0h / probe 16).
- R3 STOP RULE PRE-REGISTERED + FROZEN (r3_verdict.py, UNRUN). THRESHOLDS UNCHANGED: P1 McNemar
  p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20 flags only. Only the REFERENT moved (D39):
  the bar is the measured same-load-config baseline, read from the artifact, not the literal 0.381.
- Host tests via `uv run --frozen pytest`; verifier (yosys) container-only, so grading + build_pairs
  on REAL artifacts runs INSIDE rtlforge-verifier:r0 (--network none).

## Open risks
- The dtype-matched baseline is NOT yet measured — the referent is defined, its VALUE is TBD. Leg B
  (float16 public) separates quantization from library drift since R1c; if leg B also moves, say both.
- Pool skew: 77% of POOL is templated_seq but the <=35% cap binds on PAIRS; watch realized share.
- Memorization latent (R2f probe delta +0.267, an internal within-load contrast, unaffected by D38).
- No R3 number exists yet — verdict falsifiable but UNRUN. Machinery outputs are NOT results.

## NEXT ACTION
Run JOB 0 (sft/kaggle/R3_RUN.md): point kernel-metadata.json at kernel_r3_baseline.py, push, SMOKE
then full on GPU T4x2. Require three lines in order: `[kernel] unit=R3-2d
script=kernel_r3_baseline.py`, `[preflight] payload OK`, `[budget] ... verdict=OK`. ABORT on any
other script name, on TRAIN_LOG/adapter output, or on verdict=ABORT. Copy back
r3_baseline_preds.jsonl, grade it offline in the verifier container -> the verdict's baseline
referent. THEN run candidate generation (kernel_r3), and only then R3-3.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
