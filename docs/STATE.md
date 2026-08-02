# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS,
commits. Guard: scripts/check_state.py. Vocab: DONE|IN_PROGRESS|NEXT|pending, one active.
Updated: 2026-08-02
Phase: RTLForge R3-2m — LEG B GRADED offline; verdict MIXED_UNRESOLVED. fp16 public = 50/155 (0.323),
between base@4bit 46/155 (0.297) and R1c float16 59/155 (0.381). Pre-committed classify(): McNemar(B,A)
p=0.481 (>=0.05) AND Wilson95(B)=[0.254,0.400] CONTAINS 0.381 -> neither QUANT nor DRIFT. OPEN BLOCKER
(quant vs library drift) STAYS OPEN; no candidate generation. base@4bit remains the sole referent.
Last unit: R3-2m — (1) D57: staged 352 = HEAD(197 leg A) (+) worktree(155 leg B) losslessly (operator
replaced not appended); provenance json records shas; leg A first-197 byte-identical to HEAD. (2) leg B
graded hermetically -> grade_base_fp16.json; leg A re-graded -> _regrade_A_check.json CONTROL reproduces
46/155,6/12,8/30 (reconstruction lossless). (3) grade_r2f gained OPTIONAL --leg (default None unchanged).
(4) r3_leg_compare.py (pure python) -> leg_compare.json. grade_base_4bit.json sha UNCHANGED.

## Locked decisions — load-config confound + amendment (read first)
R1c measured base public pass@1=0.381 UNQUANTIZED float16; R3 generates AND evaluates 4-bit NF4 (D38), so
pre-reg P1/P3 would compare across load configs (a quant confound). Fix D39: re-measure the baseline under
the arm's load config; the REFERENT is amended before any R3 number is seen. THRESHOLDS UNCHANGED (P1
McNemar p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20 flags) — only the referent moved:
0.381/1.000 -> base@4bit Leg A. Cross-load pass@1 REFUSED. Base LOCKED qwen2.5-coder-7b; R0 verifier oracle;
seed by code (D40). D56: R3-3 loads/evals under R3_ARM_LOAD_CONFIG (double_quant=False).

## The baseline job — decode = frozen R1c greedy (do_sample=False, 1024); NO R3 number exists
- LEG A (referent): 4-bit NF4, 197 rows -> grade_base_4bit.json. public 0.297 (46/155) / held 0.500 (6/12)
  / probe 0.267 (8/30). Amends R1c float16 (0.381/1.000, preserved). SHA git-certified, unchanged by R3-2m.
- LEG B (check, R3-2m): fp16 unquantized public 155 (device_map=auto). 50/155 (0.323) -> grade_base_fp16.json.
  MIXED: fp16 lands BETWEEN 4bit and R1c; n=155 CI too wide to attribute. Diagnostic B-vs-R1c (paired,
  same 155 fp16 tasks) McNemar p=0.108 (17 R1c-only vs 8 B-only) — suggestive drop, not decisive.
- R2f within-dtype recompute STILL UNRUN (D54/D55): needs R2f eval under double_quant=False (~1.4h). r3_verdict UNRUN.

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base (FLOAT16 public 0.381/held 1.000); R2 SFT data (501 ex); R2e
  INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN, requires R2f re-eval).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2l pre-launch — load-config guard + amendment; seed by code; Kaggle-loadable kernels;
  double_quant knob + DERIVED load_config + R3_ARM_LOAD_CONFIG single source (D56).
- [DONE] GRADE LEG A — 197 rows graded hermetically -> base@4bit referent (grade_base_4bit.json).
- [DONE] R3-2d LEG B — 155 fp16 rows produced (device_map=auto); reconstructed + graded offline in R3-2m.
- [DONE] R3-2m — D57 stage 352 (sft/data/r3_baseline_preds.provenance.json); grade leg B
  (sft/runs/r3_baseline/grade_base_fp16.json) + leg A control (sft/runs/r3_baseline/_regrade_A_check.json,
  46/155,6/12,8/30); pre-committed verdict MIXED_UNRESOLVED (sft/runs/r3_baseline/leg_compare.json).
- [NEXT] R3-2n DIAGNOSTIC — 30-row probe under R1c's EXACT pinned library versions vs the current Kaggle
  image, to split the residual fp16 gap (R1c 59 vs Leg B 50) into library drift vs run-to-run noise.
- [pending] R3-2 candidate generation (BLOCKED by open blocker); R3-3 pairs + preference-train + verdict; R4; Paper.

## Open risks
- OPEN BLOCKER: public drop is QUANTIZATION vs LIBRARY DRIFT — UNRESOLVED. Leg B fp16 (50) neither
  reproduced R1c (59) nor matched 4bit (46); MIXED verdict, no candidate generation until R3-2n resolves.
- HELD-SPLIT POWER (n=12): 6/12 has 95% CI ~[0.25,0.75]; P3 (held drop<=1) WEAK. PRE-REGISTERED, UNCHANGED.
- D54: R2f within-dtype UNCERTIFIED (double_quant differs). Under STACK-DRIFT risk, ALL pre-R3 float16
  numbers (incl. R2f 0.381-era) are non-comparable to R3 — R2f re-eval mandatory before any R2f claim.

## NEXT ACTION
R3-2n (HUMAN-run Kaggle diagnostic): re-run the base fp16 public probe (>=30 rows) pinned to R1c's EXACT
library versions (transformers/torch/etc. from the R1c run manifest) vs the current Kaggle image, decode
frozen R1c greedy 1024, device_map=auto. If pinned-version fp16 reproduces R1c ~59/155 -> LIBRARY DRIFT
(retire 0.381 as referent, base@4bit sole referent, R2f re-eval mandatory). If it still lands ~50 ->
run-to-run/seed noise, base@4bit confound is quantization-dominated. Grade OFFLINE in rtlforge-verifier:r0
to a SEPARATE file; do NOT overwrite grade_base_4bit/fp16.json. THEN revisit candidate generation.
