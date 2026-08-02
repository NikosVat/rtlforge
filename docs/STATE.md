# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS,
commits. Guard: scripts/check_state.py. Vocab: DONE|IN_PROGRESS|NEXT|pending, one active.
Updated: 2026-08-02
Phase: RTLForge R3-2n — DRIFT FORENSICS DONE; verdict NONDETERMINISM_ONLY. Regrading R1c's UNCHANGED gens
under the current r0 reproduces 59/155 EXACTLY (0 flips) -> VERIFIER clean; R1c-vs-LegB fp16 text identity
=0.045 (7/155), all 25 pass-flips on DIVERGENT text -> generation-driven; versions UNRECORDED both sides.
=> the fp16 gap is sharded-fp16 (device_map=auto, 2xT4) RUN-TO-RUN NONDETERMINISM; single-run pass@1 is not
a sufficient statistic. base@4bit sole referent; NO candidate generation.
Last unit: R3-2n-a — SESSION HYGIENE: report_back + STATE.md ## SESSION answer 'clear code chat?'/'new brain
chat?' every unit with a computed reason (scripts/session_hygiene.py; check_state fails if ## SESSION missing
or self-contradictory). [R3-2n: drift_forensics.json + _regrade_R1c_under_r0.json; immutable shas UNCHANGED.]

## Locked decisions — load-config confound + drift verdict (read first)
R1c measured base public pass@1=0.381 UNQUANTIZED float16; R3 generates AND evaluates 4-bit NF4 (D38), so
pre-reg P1/P3 compared across load configs (quant confound). Fix D39: re-measure baseline under the arm's
load config; REFERENT amended before any R3 number. THRESHOLDS UNCHANGED (P1 McNemar p<0.05, P2 breaks<=2,
P3 held drop<=1, P4 delta>=+0.20) — only the referent moved: 0.381/1.000 -> base@4bit Leg A. Base LOCKED
qwen2.5-coder-7b; R0 verifier oracle; seed by code (D40). D56: R3-3 evals under R3_ARM_LOAD_CONFIG
(double_quant=False). D58: fp16 gap is NONDETERMINISM (verifier reproduces R1c bit-for-bit); R1c 0.381 NOT
retired but is a single draw from a nondeterministic generator, as is base@4bit 0.297.

## The baseline job — decode = frozen R1c greedy (do_sample=False, 1024); NO R3 number exists
- LEG A (referent): 4-bit NF4, 197 rows -> grade_base_4bit.json. public 0.297 (46/155) / held 0.500 (6/12)
  / probe 0.267 (8/30). Amends R1c float16 (0.381/1.000, preserved). SHA git-certified, unchanged R3-2m/2n.
- LEG B (check): fp16 public 155 (device_map=auto) 50/155 (0.323) -> grade_base_fp16.json. R3-2n: gap = noise.
- R2f within-dtype recompute STILL UNRUN (D54/D55): needs R2f eval under double_quant=False (~1.4h).

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base (FLOAT16 public 0.381/held 1.000); R2 SFT data (501 ex); R2e
  INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN, requires R2f re-eval).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2l pre-launch — load-config guard + amendment; seed by code; double_quant knob + DERIVED
  load_config + R3_ARM_LOAD_CONFIG single source (D56). GRADE LEG A -> base@4bit referent.
- [DONE] R3-2d/2m — LEG B produced + reconstructed (D57); grade leg B + leg A control (46/155,6/12,8/30).
- [DONE] R3-2n DRIFT FORENSICS — P0 regrade 59/155 reproduced, P1 identity 0.045 (25 flips all divergent),
  P2 versions unrecorded; pre-committed verdict NONDETERMINISM_ONLY (D58).
- [DONE] R3-2n-a SESSION HYGIENE — report_back/STATE ## SESSION verdicts (session_hygiene.py + check_state).
- [NEXT] R3-2o PRE-REGISTRATION AMENDMENT — redefine P1 McNemar over a variance-aware protocol (n>=3 seeds
  OR a fixed single-device sharding config), written as an amendment in DECISIONS, BEFORE any R3 number.
- [pending] R3-2 candidate generation; R3-3 pairs + preference-train + verdict; R4; Paper.

## Open risks
- RESOLVED (D58): the drop is NEITHER pure quant NOR library drift but sharded-fp16 RUN-TO-RUN NONDETERMINISM
  (verifier reproduces R1c 59/155 bit-for-bit; fp16 gens differ at 95% of tasks). CONSEQUENCE: every single-run
  pass@1 (0.381/0.297/0.323) carries unmeasured variance; no pairwise McNemar valid until R3-2o pre-registers
  the variance-aware protocol. Caveat: versions unrecorded => "same stack" assumed, not proven.
- HELD-SPLIT POWER (n=12): 6/12 has 95% CI ~[0.25,0.75]; P3 (held drop<=1) WEAK. PRE-REGISTERED, UNCHANGED.
- D54: R2f within-dtype UNCERTIFIED (double_quant differs); R2f re-eval mandatory before any R2f claim.

## NEXT ACTION
R3-2o (planning + code, offline): write the PRE-REGISTRATION AMENDMENT mandated by D58 — redefine P1's McNemar
over a variance-aware protocol (n>=3 seeds OR a fixed single-device sharding, e.g. device_map={'':0} for arm
and referent so greedy decode is reproducible) and record it in DECISIONS BEFORE any R3 number. Every future
generation run MUST record library versions (torch/transformers/accelerate/bitsandbytes/tokenizers/CUDA +
model revision) so a repeat is distinguishable from GENERATION_DRIFT. THEN revisit candidate generation.
## HUMAN ACTION
None — R3-2n reached a full verdict offline (NOT BRANCH F); no Kaggle probe. Next is a DECISIONS-only
pre-registration amendment (R3-2o), no GPU.
## SESSION
clear code chat: YES — R3-2n-a committed clean, host+gate green, STATE OK, no FLAGS.
new brain chat:  YES — STATE self-sufficient (NEXT ACTION set; R3-2n/2n-a numbers live in RESULTS).
paste forward: nothing — this STATE + RESULTS carry every number the next unit (R3-2o) needs.
