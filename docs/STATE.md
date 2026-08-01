# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS,
commits. Guard: scripts/check_state.py. Status vocab: DONE|IN_PROGRESS|NEXT|pending, exactly one active.
Updated: 2026-08-02
Phase: RTLForge R3-2d dtype-matched BASE baseline — HUMAN Kaggle run, EVAL ONLY (no training). All
machine-side work DONE (R3-2a..2i); the next artifact must come from the operator's Kaggle run.
Last unit: R3-2i — SMOKE now prints the [budget] projection (probe = min(16, n_tasks) in smoke only,
flagged high-variance; full-run probe 16 unchanged); STATE.md made self-sufficient.

## Locked decisions — why the baseline job exists: load-config confound + amendment (read first)
R1c measured base public pass@1=0.381 / held=1.000 loaded UNQUANTIZED float16; R3 generates AND
evaluates 4-bit NF4 (D38), so the pre-reg P1/P3 criteria would compare pass@1 ACROSS load configs (a
quant confound). Fix D39: re-measure the baseline NOW under the arm's load config; the verdict's
REFERENT is amended before any R3 number is seen. THRESHOLDS UNCHANGED (P1 McNemar p<0.05, P2
breaks<=2, P3 held drop<=1, P4 delta>=+0.20 flags only) — only the referent moved: no longer the
literal 0.381/1.000 but the base@4bit values LEG A produces. Cross-load pass@1 comparison is REFUSED
(non-zero). Base model LOCKED qwen2.5-coder-7b; verifier is the hermetic R0 oracle; seed set by code (D40).

## The baseline job (R3_RUN.md JOB 0) — decode = frozen R1c greedy (do_sample=False, 1024)
- LEG A (REQUIRED = new referent): 4-bit NF4, held12+public155+probe30 = 197 rows, written first+complete (timeout-safe) -> r3_baseline_preds.jsonl.
- LEG B (check): float16 unquantized, public 155 — separates QUANTIZATION from LIBRARY DRIFT since R1c
  (transformers 5.14.1/torch 2.10/trl 1.9.1): B~=0.381 => gap is quant; B moved too => stack drifted, say both.
- r3_verdict.py reads the baseline FROM the graded artifact, REFUSES on load_config mismatch (D39).
- r2f_recompare.py committed UNRUN — runs FREE (no GPU) off stored sft/runs/r2f_7b/preds.jsonl once LEG A lands.

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base qwen2.5-coder-7b (FLOAT16 public 0.381/held 1.000); R2 SFT
  data (501 ex); R2e INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2i pre-launch — ingest/fail-cheap; load-config guard + verdict amendment; seed by code;
  kernels loadable on Kaggle; PUSH-OR-FAIL w/ byte-identical readback; nested-mount bootstrap; SMOKE
  previews [budget]. Host tests + offline docker gate green.
- [NEXT] R3-2d baseline JOB — operator Kaggle run: SMOKE rehearsal (5 pass lines incl [budget]) then
  full run PENDING -> 197+155 preds -> grade -> baseline referent. NO R3 number yet.
- [pending] R3-2 candidate generation (AFTER baseline); R3-3 pairs + preference-train from BASE + verdict; R4 release; SpecGuard S0-S4; Paper.

## R3-2 candidate generation (the job AFTER the baseline)
kernel_r3.py SAMPLED k=8 over 350 pool prompts = 2800 completions. Decode SEPARATION LOCKED: gen
temp0.8/top_p0.95, base seed 20260729, per-candidate seed=SEED+idx POSITION-INDEPENDENT (D40); EVAL
stays R1c greedy. Budget PRE-REG 9.0h/session + probe 16 (D37); SHARD=i/N + merge available. Pairs
LOCKED: composite D33, <=35% templated_seq PAIR cap D35, abstention separate D34.

## Open risks
- Pool skew: 77% of POOL is templated_seq but the <=35% cap binds on PAIRS — watch realized share.
- Memorization latent (R2f probe delta +0.267, within-load, unaffected by D38); P4 flags only.
- D45 DEFERRED (post-baseline): payload ships its OWN verifier, pin checked by payload code — not yet reconciled with the hermetic container; R3-2g did not touch it.
- NO R3 number exists yet — verdict falsifiable but UNRUN; machinery outputs are NOT results.

## NEXT ACTION
HUMAN ACTION — run the full R3-2d baseline (R3_RUN.md JOB 0). Push ONLY via `SMOKE=1 PUSH=1 bash
sft/kaggle/build_and_push.sh`, then `PUSH=1 bash sft/kaggle/build_and_push.sh` (KERNEL defaults
kernel_r3_baseline.py; never edit kernel-metadata.json or push by hand). Each push must end `[push]
readback OK: Kaggle holds <sha>` — exit 0 without it = STOP. Confirm run-page line 1 `[kernel]
unit=R3-2d script=kernel_r3_baseline.py` + line 2 `[bootstrap] payload
root=/kaggle/input/datasets/<owner>/rtlforge-sft-r2e`. SMOKE (T4x2) shows 5 pass lines incl [budget];
full run: leg A 197 then leg B 155 (ABORT on `[budget] verdict=ABORT`). Copy back
r3_baseline_preds.jsonl -> sft/data/ and r3_baseline_meta.json -> sft/runs/r3_baseline/; grade OFFLINE
in rtlforge-verifier:r0 -> sft/runs/r3_baseline/grade_base_4bit.json (the referent). THEN kernel_r3
(`KERNEL=kernel_r3.py`).
