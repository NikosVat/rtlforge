# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS, commits. Guard: scripts/check_state.py. Vocab: DONE|IN_PROGRESS|NEXT|pending, one active.
Updated: 2026-08-04
Phase: RTLForge R3-2r — SCREEN INSTALLED, AUDIT READS **PENDING_RERUN**, BLOCKER STILL OPEN. The hardened SCREEN_N=30 run (screen attempt 3) is now at the canonical paths. Audit verbatim: a. copy=SCHEMA_INSUFFICIENT (completion 30/30 identical, raw line 0/30 identical, per-run fields NONE) | b. subset=PASS | c. grade=PASS (19/30 vs 19/30) | d. provenance=PROVENANCED. b/c/d moved to PASS; a. is the SOLE failing check. No decision, no D63. base@4bit 0.297 stays UNDECIDED and protocol_selected.json stays unreadable by consumers.
Last unit: R3-2r — placement tool + 13 tests; run installed (preds 74d75024.., env beb6b526..), run-1 archived byte-exact (377acbf5..); grade→ingest→audit run hermetically; chain STOPPED at the audit.

## Locked decisions — load-config confound, drift verdict, P1 form (read first)
R1c base public 0.381 was UNQUANTIZED float16; R3 generates AND evaluates 4-bit NF4 (D38), so pre-reg P1/P3 compared across load configs. D39: re-measure under the arm's load config — REFERENT moved 0.381/1.000 -> base@4bit Leg A, THRESHOLDS UNCHANGED (P1 p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20). Base LOCKED qwen2.5-coder-7b; R0 verifier oracle; seed by code (D40); D56 evals under R3_ARM_LOAD_CONFIG (double_quant=False). D58: the fp16 gap is NONDETERMINISM (verifier reproduces R1c bit-for-bit). D59: P1 is variance-aware, SELECTED by the screen, thresholds UNCHANGED in BOTH branches; supersedes D58's "n>=3 seeds" (greedy decode has no seed — the lever is replicate re-execution); retires BRANCH F. D60: ingest is HARD-FAIL/no-repair and an ABSENT screen is PENDING, never a default. D61: a screen whose rows cannot be told apart from a COPY, or whose stack is unrecorded, is PROVISIONAL — the selector's label is not a certification; reconstructing versions from the Leg A run/host/lockfile was considered and REJECTED (inference, not measurement).

## The baseline job — decode = frozen R1c greedy (do_sample=False, 1024); NO R3 number exists
- LEG A (referent): 4-bit NF4, 197 rows -> grade_base_4bit.json. public 0.297 (46/155) / held 0.500 (6/12) / probe 0.267 (8/30). Amends R1c float16 (0.381/1.000, preserved). SHA git-certified 00cdef9e.., UNCHANGED through R3-2r.
- LEG B (check): fp16 public 50/155 (0.323) -> grade_base_fp16.json. Gap vs R1c 59/155 = run-to-run noise (D58).
- R2f within-dtype recompute STILL UNRUN (D54/D55): needs R2f eval under double_quant=False (~1.4h).

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base (FLOAT16 public 0.381/held 1.000); R2 SFT data (501 ex); R2e INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN, requires R2f re-eval).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2m pre-launch — load-config guard + amendment; seed by code; DERIVED load_config + R3_ARM_LOAD_CONFIG single source (D56); LEG A graded -> referent; LEG B reconstructed + graded (D57).
- [DONE] R3-2n/2n-a — drift forensics (regrade reproduced 59/155, identity 0.045 -> NONDETERMINISM_ONLY); session hygiene verdicts in report_back + STATE ## SESSION.
- [DONE] R3-2o PRE-REGISTRATION AMENDMENT — sft/eval/r3_p1_protocol.py holds the FROZEN selector + both protocols + the screen comparator; D59 recorded; SCREEN_N knob staged; NO R3 number.
- [DONE] R3-2p/2q-a/2q-b screen machinery — ingest + frozen selector; the 4-check audit; push wiring root-caused and made fail-loud (D61, D62).
- [IN_PROGRESS] R3-2r 4-BIT DETERMINISM SCREEN — hardened run INSTALLED at canonical paths (sft/eval/r3_screen_place.py, archive + sft/runs/r3_baseline/screen_placement.json). Ingest says 30/30 -> DETERMINISTIC_4BIT, but the GATE is the audit and it says PENDING_RERUN on check a. alone. Selection PROVISIONAL, blocker OPEN, referent NOT final.
- [pending] R3-2 candidate generation; R3-3 pairs + preference-train + verdict; R4; Paper.

## Open risks
- **CHECK (a) IS UNSATISFIABLE AS WRITTEN — a rerun cannot clear it.** copy_check computes `distinguishing = set(screen_keys) & set(leg_a_keys) & set(RUN_FIELDS)`: the per-run field must be on BOTH sides. The screen NOW carries run_id/run_started_utc/kernel_script (run_id 919b73d2-..) and 0/30 raw lines match Leg A, so it is demonstrably not a `cp` — but the git-certified, READ-ONLY referent predates the hardened kernel and can never carry a run stamp, so the intersection is empty by construction for ANY screen. test_overall_is_certified_only_when_all_four_pass only reaches INDEPENDENT by stamping the BASELINE fixture too. This is recorded as a FINDING; changing the gate is a DECISION for the orchestrator, never a repair inside a unit.
- Until independence is established some other way, every single-run pass@1 (0.381/0.297/0.323) still carries unmeasured variance and NO pairwise McNemar is valid. D59 stays pre-registration ONLY while no R3 number exists — do NOT generate candidates first.
- HELD-SPLIT POWER (n=12): 6/12 has 95% CI ~[0.25,0.75]; P3 (held drop<=1) WEAK. PRE-REGISTERED, UNCHANGED.
- D54: R2f within-dtype UNCERTIFIED (double_quant differs); R2f re-eval mandatory before any R2f claim.
- The gate now runs the WHOLE suite in the hermetic image. Four cases are excluded BY NAME in scripts/unit_gate.sh because the minimal R0 image cannot import their deps (pydantic_settings, yaml, ruff) — environmental, predating this unit, not logic failures.

## NEXT ACTION
ORCHESTRATOR DECISION REQUIRED — do NOT rerun the screen and do NOT generate candidates. Decide how check (a) establishes INDEPENDENCE against an unstamped, read-only referent, given b/c/d now PASS and the screen is provenanced and demonstrably not a copy. The evidence is on disk: sft/runs/r3_baseline/screen_audit.json, screen_placement.json, screen_env.json, and the run-1 file preserved at archive/r3_screen_preds.r3-2p-run1.jsonl. Whatever is chosen must be written as a DECISION first and only then reflected in code; r3_screen_audit.py must not be edited to make a screen pass.
## HUMAN ACTION — none. A fourth screen run would reproduce PENDING_RERUN exactly (the referent side of the intersection cannot change), so it would cost ~16 min of T4 for zero new information. Nothing to push, nothing to copy back.
## SESSION
clear code chat: YES — R3-2r committed clean, host green (419 passed / 0 failed), hermetic gate green (1182 passed / 0 failed), STATE OK.
new brain chat:  YES — STATE self-sufficient (the audit verbatim + the unsatisfiable-check finding are above; R3-2r numbers in RESULTS).
paste forward: nothing — this STATE + the R3-2r RESULTS block carry the whole decision; the missing input is a human/orchestrator ruling on check (a), not another run.
