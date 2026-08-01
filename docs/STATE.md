# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS,
commits. Guard: scripts/check_state.py. Status vocab: DONE|IN_PROGRESS|NEXT|pending, exactly one active.
Updated: 2026-08-02
Phase: RTLForge R3-2d baseline — LEG A GRADED (base@4bit referent LANDED); LEG B PENDING (first run
OOMed on one T4, now device_map=auto across both — R3-2j). The P1/P3 referent now exists as a real
number; next artifact is the operator's Leg B rerun so quant-vs-drift can be split.
Last unit: GRADE LEG A — validated 197 rows (12/155/30, all leg=A_4bit_nf4, no smoke, one load_config)
and graded hermetically (--network none) -> base@4bit public 0.297 (46/155) / held 0.500 (6/12) /
probe 0.267 (8/30). check_state now FAILS if a DONE-declared path is absent from disk (this unit's fix).

## Locked decisions — why the baseline job exists: load-config confound + amendment (read first)
R1c measured base public pass@1=0.381 / held=1.000 loaded UNQUANTIZED float16; R3 generates AND
evaluates 4-bit NF4 (D38), so the pre-reg P1/P3 criteria would compare pass@1 ACROSS load configs (a
quant confound). Fix D39: re-measure the baseline under the arm's load config; the verdict REFERENT is
amended before any R3 number is seen. THRESHOLDS UNCHANGED (P1 McNemar p<0.05, P2 breaks<=2, P3 held
drop<=1, P4 delta>=+0.20 flags only) — only the referent moved: no longer 0.381/1.000 but the base@4bit
LEG A values. Cross-load pass@1 comparison REFUSED. Base LOCKED qwen2.5-coder-7b; R0 verifier oracle; seed by code (D40).

## The baseline job (R3_RUN.md JOB 0) — decode = frozen R1c greedy (do_sample=False, 1024)
- LEG A GRADED = referent: 4-bit NF4, 197 rows -> sft/data/r3_baseline_preds.jsonl, graded ->
  sft/runs/r3_baseline/grade_base_4bit.json. base@4bit public 0.297 (46/155) / held 0.500 (6/12) /
  probe 0.267 (8/30). AMENDS R1c float16 referent (public 0.381 / held 1.000), preserved for the record.
- LEG B PENDING (check): fp16 unquantized public 155 = R1c's EXACT config incl device_map=auto (both T4s).
  First run OOMed (13.36 GiB on one 14.56 GiB T4); FIXED + inter-leg VRAM release + LEG=B resume (R3-2j). It
  separates QUANTIZATION from LIBRARY DRIFT since R1c: B~=0.381 => gap is quant; B moved => stack drifted, say both.
- r3_verdict.py reads baseline FROM the graded artifact, REFUSES on load_config mismatch (D39). NOT run (no R3 arm yet).
- r2f_recompare.py RAN -> REFUSED (LOAD CONFIG MISSING): the r2f preds (sft/runs/r2f_7b/preds.jsonl) predate
  D38 and record NO load_config, so within-dtype parity cannot be VERIFIED (D54). Provisional direct compute
  (parity by provenance only): base@4bit 0.297 vs R2f 0.400, b=29/c=13, McNemar p=0.0195 — would COMPLICATE
  R2-CLOSE if the 4-bit provenance holds; UNCERTIFIED until R2f is regenerated with load_config recorded.

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base qwen2.5-coder-7b (FLOAT16 public 0.381/held 1.000); R2 SFT
  data (501 ex); R2e INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2j pre-launch — load-config guard + verdict amendment; seed by code; kernels loadable on
  Kaggle; PUSH-OR-FAIL readback; nested-mount bootstrap; SMOKE previews [budget]; conservative probe +
  Leg B device_map=auto/VRAM/resume. Host + offline docker gate green. LEG A landed + GRADED (base@4bit).
- [DONE] GRADE LEG A — validated 197 rows, graded hermetically -> base@4bit referent; r2f_recompare REFUSED
  (r2f load_config unrecorded, D54); check_state now fails on absent DONE-declared paths (guard + test).
- [NEXT] R3-2d LEG B — operator rerun `LEG=B PUSH=1 ...` (Leg A rows resume-skipped) -> +155 fp16 preds
  -> grade both legs offline -> baseline referent. NO R3 number yet.
- [pending] R3-2 candidate generation (AFTER baseline); R3-3 pairs + preference-train from BASE + verdict; R4 release; SpecGuard S0-S4; Paper.

## R3-2 candidate generation (the job AFTER the baseline)
kernel_r3.py SAMPLED k=8 over 350 pool prompts = 2800 completions. At realized 31.8 s/cand that projects
2800×31.8s = ~24.7h => 3 shards at the 9.0h budget (SHARD=i/N + merge). Decode SEPARATION LOCKED: gen
temp0.8/top_p0.95, per-candidate seed=SEED+idx POSITION-INDEPENDENT (D40); EVAL stays R1c greedy. Budget
PRE-REG 9.0h + probe 16 ×1.5 (D37/D52). Pairs LOCKED: composite D33, <=35% seq cap D35, abstention D34.

## Open risks
- Pool skew: 77% of POOL is templated_seq but the <=35% cap binds on PAIRS — watch realized share.
- Memorization latent (R2f probe delta +0.267, within-load, unaffected by D38); P4 flags only.
- D45 DEFERRED (post-baseline): payload ships its OWN verifier, pin checked by payload code — not yet reconciled with the hermetic container.
- D54: R2f within-dtype comparison is UNCERTIFIED — r2f preds carry no load_config, so parity is by provenance
  only; the provisional p=0.0195 that would complicate R2-CLOSE cannot be trusted until R2f is re-graded with load recorded.
- NO R3 number exists yet — verdict falsifiable but UNRUN; machinery outputs are NOT results.

## NEXT ACTION
HUMAN ACTION — rerun R3-2d LEG B (the fix). `SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh` then
`LEG=B PUSH=1 bash sft/kaggle/build_and_push.sh` (KERNEL defaults kernel_r3_baseline.py; never edit
kernel-metadata.json or push by hand). Push must end `[push] readback OK ...` or STOP. On the run page
confirm line 1 `[kernel] unit=R3-2d script=kernel_r3_baseline.py`; Leg A's 197 rows resume-skip, Leg B
adds 155 fp16 (device_map=auto, both T4s) — watch for OOM, plus [vram]/[realized] lines. Copy back the
appended Leg B rows + r3_baseline_meta.json; grade the fp16 leg OFFLINE in rtlforge-verifier:r0 to a
SEPARATE file (do NOT overwrite grade_base_4bit.json — Leg A's referent is already graded and committed).
Compare B's public vs base@4bit 0.297 to split quant-vs-drift. THEN R3-2 candidate gen (`KERNEL=kernel_r3.py`, 3 shards).
