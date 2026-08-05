# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS, commits. Guard: scripts/check_state.py. Vocab: DONE|IN_PROGRESS|NEXT|pending, one active.
Updated: 2026-08-05
Phase: RTLForge R3-2 CANDIDATE GENERATION — **SCREEN CERTIFIED, BLOCKER CLOSED**. The R3-2s audit, run ONCE under the copy-check spec v2 pre-registered as D63 BEFORE any code existed, read: a. copy=DISTINGUISHABLE (completion 30/30 identical, run_id 919b73d2-8ece-4ae5-ba00-7fe2fa7c79f1) | b. subset=PASS | c. grade=PASS (19/30 vs 19/30) | d. provenance=PROVENANCED | determinism=DETERMINISTIC_4BIT | OVERALL=INDEPENDENT_PROVENANCED. D64: base@4bit public 0.297 (46/155) is EXACT & FINAL; protocol_selected.json is RELEASED carrying copy_check_spec v2; protocol (a) SINGLE-RUN-VALID stands, k=3 NOT required.
Last unit: R3-2s — D63 (v2 spec) committed before code; v2 implemented; 20 adversarial synthetic fixtures + a 3-test negative control on the unstamped run 1; gate skip list replaced by a host_only MARKER; audit suite de-circularized; audit re-run once. NO new Kaggle run — the defect was the comparator, not the artifact.

## Locked decisions — load-config confound, drift verdict, P1 form (read first)
R1c base public 0.381 was UNQUANTIZED float16; R3 generates AND evaluates 4-bit NF4 (D38), so pre-reg P1/P3 compared across load configs. D39: re-measure under the arm's load config — REFERENT moved 0.381/1.000 -> base@4bit Leg A, THRESHOLDS UNCHANGED (P1 p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20). Base LOCKED qwen2.5-coder-7b; R0 verifier oracle; seed by code (D40); D56 evals under R3_ARM_LOAD_CONFIG (double_quant=False). D58: the fp16 gap is NONDETERMINISM (verifier reproduces R1c bit-for-bit). D59: P1 is variance-aware, SELECTED by the screen, thresholds UNCHANGED in BOTH branches; retires BRANCH F. D60: ingest is HARD-FAIL/no-repair and an ABSENT screen is PENDING. D61: an untellable-from-a-copy or unrecorded-stack screen is PROVISIONAL. **D63: copy-check v2 — stamps read SCREEN-SIDE against screen_env.json; v1's both-sides rule was VACUOUS (the frozen referent predates the stamping kernel), so the correction is a loosening of an unsatisfiable check. D64: the screen is CERTIFIED; blocker CLOSED; referent FINAL.**

## The baseline job — decode = frozen R1c greedy (do_sample=False, 1024); NO R3 number exists
- LEG A (referent): 4-bit NF4, 197 rows -> grade_base_4bit.json. public **0.297 (46/155) EXACT & FINAL** / held 0.500 (6/12) / probe 0.267 (8/30). Amends R1c float16 (0.381/1.000, preserved, ADVISORY-ONLY). SHA git-certified 00cdef9e.., UNCHANGED through R3-2s.
- LEG B (check): fp16 public 50/155 (0.323) -> grade_base_fp16.json. ADVISORY-ONLY; never enters P1-P4.
- R2f within-dtype recompute STILL UNRUN (D54/D55): needs R2f eval under double_quant=False (~1.4h).

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base (FLOAT16 public 0.381/held 1.000); R2 SFT data (501 ex); R2e INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2m pre-launch — load-config guard + amendment; seed by code; DERIVED load_config + R3_ARM_LOAD_CONFIG single source (D56); LEG A graded -> referent; LEG B reconstructed + graded (D57).
- [DONE] R3-2n/2n-a — drift forensics (regrade reproduced 59/155, identity 0.045 -> NONDETERMINISM_ONLY); session hygiene verdicts in report_back + STATE ## SESSION.
- [DONE] R3-2o PRE-REGISTRATION AMENDMENT — frozen selector + both protocols + the screen comparator; D59; SCREEN_N knob staged.
- [DONE] R3-2p/2q-a/2q-b screen machinery — ingest + frozen selector; the 4-check audit; push wiring root-caused and made fail-loud (D61, D62).
- [DONE] R3-2r/R3-2s 4-BIT DETERMINISM SCREEN — hardened SCREEN_N=30 run installed at canonical paths, then CERTIFIED by copy-check v2: OVERALL INDEPENDENT_PROVENANCED, DETERMINISTIC_4BIT 30/30. Blocker CLOSED, selection RELEASED, referent FINAL (D63, D64).
- [NEXT] R3-2 CANDIDATE GENERATION — the first R3 number. protocol_selected.json is now readable through require_certified_selection(); protocol (a) SINGLE-RUN-VALID, one run per config.
- [pending] R3-3 pairs + preference-train + verdict; R4; Paper.

## Open risks
- **DISTINGUISHABLE IS NOT PROOF FROM FILE CONTENT ALONE.** A `cp` of Leg A with stamps bolted on afterwards is BYTE-FOR-BYTE what a deterministic rerun produces, so no in-file rule separates them; any rule that did would make DETERMINISTIC_4BIT unreachable for every artifact (the vacuity D63 removed, from the other side). The release rests on the stamp being tied to evidence produced OUTSIDE the rows: run_id 919b73d2 on all 30 rows, matching screen_env.json's 11 MEASURED keys, the Kaggle mode banner, and that session's pip freeze. Proof pinned in tests/test_r3_screen_copycheck_v2.py. Do not overstate the claim in the paper.
- v2 check 5 (COPY_INDISTINGUISHABLE) is provably UNREACHABLE under the frozen order (checks 1 and 4 pre-empt it). KEPT deliberately as the guard that survives an order change; proof pinned in the same suite.
- screen_audit.json's `note` field is STALE — it still says protocol_selected.json is untouched and PROVISIONAL, which the release falsified. Not repaired: fixing it needs a second `--audit` invocation and NO-REPAIR was absolute at one. One-line string fix + one re-audit, next unit. The VERDICT is unaffected (the note is a constant, not a check).
- HELD-SPLIT POWER (n=12): 6/12 has 95% CI ~[0.25,0.75]; P3 (held drop<=1) WEAK. PRE-REGISTERED, UNCHANGED.
- D54: R2f within-dtype UNCERTIFIED (double_quant differs); R2f re-eval mandatory before any R2f claim.
- The gate runs the WHOLE suite in the hermetic image with NO path-level skip list. Six tests at five `host_only` marker sites are deselected, each naming the import the minimal R0 image lacks (pydantic_settings, yaml, ruff); all six are GREEN on host. Enumerable via `grep -rn host_only tests/`.

## NEXT ACTION
R3-2 CANDIDATE GENERATION — generate the R3 arm under R3_ARM_LOAD_CONFIG and grade it, producing the FIRST R3 number. Read the protocol through `r3_screen_audit.require_certified_selection()`, never by opening protocol_selected.json directly. Protocol (a) SINGLE-RUN-VALID: ONE run per config, per-task pass = that run's verdict, P1 McNemar exact two-sided over the discordant pairs. THRESHOLDS UNCHANGED (D59): P1 p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20. Compare against base@4bit public 0.297 (46/155), held 0.500 (6/12), probe 0.267 (8/30) — EXACT & FINAL, do not re-measure.
## HUMAN ACTION — none. No Kaggle run is needed to close the screen; it is closed. The next T4 spend is the R3-2 candidate generation itself.
## SESSION
clear code chat: YES — R3-2s committed clean, host green (437 passed / 0 failed), hermetic gate green (1200 passed / 0 failed / 6 deselected), STATE OK.
new brain chat:  YES — STATE self-sufficient (the certified audit verbatim, the two recorded findings and the stale-note defect are above; R3-2s numbers in RESULTS).
paste forward: nothing — this STATE plus the R3-2s RESULTS block carry the whole result. The screen question is settled; the next input is a candidate-generation run, not a decision.
