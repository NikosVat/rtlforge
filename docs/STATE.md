# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS,
commits. Guard: scripts/check_state.py. Vocab: DONE|IN_PROGRESS|NEXT|pending, one active.
Updated: 2026-08-02
Phase: RTLForge R3-2d baseline — LEG A GRADED (base@4bit = PROVISIONAL referent, pending Leg B); LEG B
PENDING (device_map=auto, both T4s — R3-2j). Self-report loophole CLOSED (R3-2l): recorded load_config is
now DERIVED from the loaded model, double_quant is a config knob, arm config single-sourced. OPEN BLOCKER:
public drop is QUANTIZATION vs LIBRARY DRIFT — only Leg B splits it.
Last unit: R3-2l — (1) train_qlora double_quant is a knob (default True; R2e/R2f unchanged); (2)
kernel_r3.derive_load_config reads the ACTUAL config off the loaded model (device_map+revision pass
through, NOT model-recoverable), _load_base records it, so a mismatched load fails assert_load_parity;
(3) R3_ARM_LOAD_CONFIG single source (LOAD_CONFIG aliases, LEG_A + R3-3 read it). D56 option (a); gates green.

## Locked decisions — why the baseline job exists: load-config confound + amendment (read first)
R1c measured base public pass@1=0.381 / held=1.000 loaded UNQUANTIZED float16; R3 generates AND evaluates
4-bit NF4 (D38), so pre-reg P1/P3 would compare pass@1 ACROSS load configs (a quant confound). Fix D39:
re-measure the baseline under the arm's load config; the REFERENT is amended before any R3 number is seen.
THRESHOLDS UNCHANGED (P1 McNemar p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20 flags) — only the
referent moved: 0.381/1.000 -> base@4bit Leg A. Cross-load pass@1 REFUSED. Base LOCKED qwen2.5-coder-7b;
R0 verifier oracle; seed by code (D40). D56: R3-3 loads/evals under R3_ARM_LOAD_CONFIG (double_quant=False).

## The baseline job (R3_RUN.md JOB 0) — decode = frozen R1c greedy (do_sample=False, 1024)
- LEG A GRADED = PROVISIONAL referent: 4-bit NF4, 197 rows -> sft/data/r3_baseline_preds.jsonl, graded ->
  sft/runs/r3_baseline/grade_base_4bit.json. base@4bit public 0.297 (46/155) / held 0.500 (6/12) / probe
  0.267 (8/30). AMENDS R1c float16 (0.381 / 1.000), preserved. Stays PROVISIONAL until Leg B.
- LEG B PENDING (check): fp16 unquantized public 155 = R1c config incl device_map=auto (both T4s). First run
  OOMed; FIXED (R3-2j). Launch-ready (R3-2k): LEG=B standalone, _done_keys resume-skips the 197 Leg A rows,
  appends 155 leg=B rows w/ own load_config, [budget]/SAFETY=1.5 fires. Expect ~1.4h+ (155 x >=31.8s; fp16
  sharded may run slower). B~=0.381 => gap is quant; B moved => stack drifted.
- r2f_recompare.py REFUSED (D54/D55): R2f grade records no load_config; provenance from the Kaggle log shows
  double_quant TRUE vs Leg A FALSE -> configs DIFFER -> NOT retrofitted. Within-dtype needs re-running R2f
  eval under double_quant=False (155 x ~31.8s = ~1.4h). UNRUN. (r3_verdict.py also UNRUN; refuses on mismatch.)

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base (FLOAT16 public 0.381/held 1.000); R2 SFT data (501 ex); R2e
  INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN, requires R2f re-eval).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2j pre-launch — load-config guard + amendment; seed by code; Kaggle-loadable kernels;
  PUSH-OR-FAIL readback; nested-mount bootstrap; SMOKE previews; conservative probe + Leg B device_map=auto.
- [DONE] GRADE LEG A — 197 rows graded hermetically -> base@4bit referent; check_state fails on absent DONE paths.
- [DONE] R3-2k — R2f provenance certified from repo+log; retrofit CLOSED (double_quant differs); Leg B launch-verified.
- [DONE] R3-2l — double_quant knob + DERIVED recorded load_config + R3_ARM_LOAD_CONFIG single source; loophole closed. D56.
- [NEXT] R3-2d LEG B — operator rerun `LEG=B PUSH=1 ...` (Leg A resume-skipped) -> +155 fp16 preds -> grade both legs offline -> split quant-vs-drift. NO R3 number.
- [pending] R3-2 candidate generation (AFTER baseline); R3-3 pairs + preference-train + verdict; R4 release; SpecGuard; Paper.

## Open risks
- OPEN BLOCKER: public drop 0.381->0.297 is QUANTIZATION vs LIBRARY DRIFT, unresolved until Leg B runs.
- HELD-SPLIT POWER (n=12): 6/12 has 95% CI ~[0.25,0.75]; P3 (held drop<=1) WEAK. PRE-REGISTERED, UNCHANGED.
- D54: R2f within-dtype UNCERTIFIED — configs differ (double_quant); p=0.0195 by-provenance only.
  Memorization latent (R2f probe delta +0.267, within-load; P4 flags only). NO R3 number exists yet.

## NEXT ACTION
HUMAN ACTION — rerun R3-2d LEG B (the fix). `SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh` then `LEG=B
PUSH=1 bash sft/kaggle/build_and_push.sh` (never edit kernel-metadata.json or push by hand). Push must end
`[push] readback OK ...` or STOP. On the run page confirm line 1 `[kernel] unit=R3-2d
script=kernel_r3_baseline.py`; Leg A's 197 rows resume-skip, Leg B adds 155 fp16 (device_map=auto, both T4s) —
watch OOM + [vram]/[budget]/[realized]. Copy back the appended Leg B rows + r3_baseline_meta.json; grade fp16
OFFLINE in rtlforge-verifier:r0 to a SEPARATE file (do NOT overwrite grade_base_4bit.json). Compare B public
vs base@4bit 0.297 to split quant-vs-drift. THEN R3-2 candidate gen.
