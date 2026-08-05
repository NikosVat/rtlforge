# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS, commits. Guard: scripts/check_state.py. Vocab: DONE|IN_PROGRESS|NEXT|pending, one active.
Updated: 2026-08-06
Phase: RTLForge R3-2 CANDIDATE GENERATION — **the arm ran, ingested, graded and evaluated CLEAN, and it carried NO INTERVENTION**. The kernel's ARM path is `_run_leg` over LEG_A_SPLITS with the SAME load config, the SAME frozen greedy decode, `no_training: True, adapter: None` — a base@4bit RE-EXECUTION. So the arm reproduced Leg A on 197/197 rows byte-for-byte, P1-P4 ran on a NULL CONTRAST (b=0 c=0 p=1.0) and returned CLOSE. That verdict STANDS and is not re-run. No candidate has been generated yet; the gate stays open.
Last unit: R3-2u — arm artifacts ingested against the frozen contract, graded offline in R0, frozen evaluator run. Found and fixed a broken freeze (D67). Determinism extended n=30 -> n=197.

## Locked decisions — load-config confound, drift verdict, P1 form (read first)
R1c base public 0.381 was UNQUANTIZED float16; R3 generates AND evaluates 4-bit NF4 (D38), so pre-reg P1/P3 compared across load configs. D39: re-measure under the arm's load config — REFERENT moved 0.381/1.000 -> base@4bit Leg A, THRESHOLDS UNCHANGED (P1 p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20). Base LOCKED qwen2.5-coder-7b; R0 verifier oracle; seed by code (D40); D56 evals under R3_ARM_LOAD_CONFIG (double_quant=False). D58: the fp16 gap is NONDETERMINISM. D59: P1 is variance-aware, SELECTED by the screen, thresholds UNCHANGED in BOTH branches. D60: ingest is HARD-FAIL/no-repair. D61: an untellable-from-a-copy screen is PROVISIONAL. D63: copy-check v2 (stamps read SCREEN-SIDE). D64: the screen is CERTIFIED, referent FINAL. D65: arm load-config parity is read from the PREDS rows — grade_base_4bit.json records NO load_config and is sha-pinned. D66: the arm contract + P1–P4 evaluator are frozen BEFORE the data; the evaluator DEFINES NOTHING. **D67: the freeze is pinned BY BYTES (6e412c6 had already drifted two frozen files); the five "no R3 number" guards are INVERTED to assert freeze-predates-data. D68: the R3-2t arm is a base re-execution, so P1-P4's CLOSE is a null contrast, not a negative result about any method.**

## The baseline job — decode = frozen R1c greedy (do_sample=False, 1024); the arm is base, re-run
- LEG A (referent): 4-bit NF4, 197 rows -> grade_base_4bit.json. public **0.297 (46/155) EXACT & FINAL** / held 0.500 (6/12) / probe 0.267 (8/30). Amends R1c float16 (0.381/1.000, preserved, ADVISORY-ONLY). sha256 9c3988bb.., UNCHANGED through R3-2u.
- LEG B (check): fp16 public 50/155 (0.323) -> grade_base_fp16.json. ADVISORY-ONLY; never enters P1-P4.
- ARM (R3-2u): 197 rows, run_id 8e5b435b, -> grade_arm_4bit.json = public 46/155, held 6/12, probe 8/30. BYTE-IDENTICAL to grade_base_4bit.json, because the completions are identical on 197/197.
- R2f within-dtype recompute STILL UNRUN (D54/D55): needs R2f eval under double_quant=False (~1.4h).

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base (FLOAT16 public 0.381/held 1.000); R2 SFT data (501 ex); R2e INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2m pre-launch — load-config guard + amendment; seed by code; DERIVED load_config + R3_ARM_LOAD_CONFIG single source (D56); LEG A graded -> referent; LEG B reconstructed + graded (D57).
- [DONE] R3-2n/2n-a — drift forensics (regrade reproduced 59/155, identity 0.045 -> NONDETERMINISM_ONLY); session hygiene verdicts in report_back + STATE ## SESSION.
- [DONE] R3-2o PRE-REGISTRATION AMENDMENT — frozen selector + both protocols + the screen comparator; D59; SCREEN_N knob staged.
- [DONE] R3-2p/2q-a/2q-b screen machinery — ingest + frozen selector; the 4-check audit; push wiring root-caused and made fail-loud (D61, D62).
- [DONE] R3-2r/R3-2s 4-BIT DETERMINISM SCREEN — hardened SCREEN_N=30 run CERTIFIED by copy-check v2: INDEPENDENT_PROVENANCED, DETERMINISTIC_4BIT 30/30. Blocker CLOSED, referent FINAL (D63, D64).
- [DONE] R3-2t ARM THE GENERATION (no GPU) — arm contract pre-registered alone (4ce8163) and the P1–P4 evaluator frozen against it (D65, D66). Kernel armed, ARM baked.
- [DONE] R3-2u INGEST + GRADE + EVALUATE THE ARM — all four artifacts conform; parity match; 12 measured env keys; 934-line pip freeze; receipt idempotent; grade byte-reproducible; frozen evaluator run UNMODIFIED -> CLOSE. Freeze repaired and pinned (D67).
- [NEXT] R3-2 CANDIDATE GENERATION — STILL OPEN. The arm that ran carries no intervention, so no candidate and no R3 contrast exists yet. Needs the sampled candidate kernel, not the baseline kernel's ARM path.
- [pending] R3-3 pairs + preference-train + verdict; R4; Paper.

## Open risks
- **THE ARM WAS A NULL CONTRAST.** kernel_r3_baseline's ARM path is `_run_leg` over LEG_A_SPLITS, same load config, same greedy decode, `adapter: None`. It re-executes the BASE. P1's b=0/c=0/p=1.0 is arithmetic, not evidence about any intervention. Do NOT present R3-2u's CLOSE in the paper as a tested hypothesis about the method — nothing was tested. What it DOES buy: the artifact contract is proven end to end, and 4-bit determinism now holds at n=197, not n=30.
- **DISTINGUISHABLE IS NOT PROOF FROM FILE CONTENT ALONE.** 197/197 identity means the arm rows are, in content, a stamped Leg A — exactly the spec section 8 scenario. The claim rests on evidence produced OUTSIDE the rows, and for the ARM all three legs are present for the first time: run_id 8e5b435b on all 197 rows, 12 MEASURED env keys, the `path=arm` banner, and a 934-line pip freeze. Never claim independence from in-file stamps.
- The R3-2p screen's pip_freeze.txt was WRITTEN but never copied back, so the repo holds no copy for the SCREEN (statement 7, screen_skiplist.json). Unchanged by R3-2u; do not cite a pip freeze the repo does not hold.
- **FROZEN FILES CAN DRIFT SILENTLY — one did.** 6e412c6 edited scripts/r3_p1p4.py and tests/test_r3_p1p4.py (comment-only) while its message claimed an unrelated bash change, and a green host suite plus a green gate never noticed. Now pinned by r3_p1_protocol.FROZEN_SHAS and checked in check_state.py (D67).
- v2 check 5 (COPY_INDISTINGUISHABLE) is provably UNREACHABLE under the frozen order (checks 1 and 4 pre-empt it). KEPT deliberately as the guard that survives an order change.
- HELD-SPLIT POWER (n=12): 6/12 has 95% CI ~[0.25,0.75]; P3 (held drop<=1) WEAK. PRE-REGISTERED, UNCHANGED.
- D54: R2f within-dtype UNCERTIFIED (double_quant differs); R2f re-eval mandatory before any R2f claim.
- The gate runs the WHOLE suite in the hermetic image with NO path-level skip list. Six tests at five `host_only` marker sites are deselected, each naming the import the minimal R0 image lacks; all six are GREEN on host. Enumerable via `grep -rn host_only tests/`.

## NEXT ACTION
DECIDE what the R3 arm actually is, then run it. R3-2u proved the pipeline but measured nothing: the ARM path in the baseline kernel re-runs the base (`adapter: None`, greedy, LEG_A_SPLITS), so P1 compared base to itself. A real R3-2 needs an arm that DIFFERS from base@4bit — the candidate-generation kernel (SAMPLED k=8, temp 0.8, top_p 0.95, seed by code) writing the candidate rows R3-3's pairs + preference-train consume. The frozen contract, the evaluator, the ingest and the grading command all now work unmodified against any conforming 197-row arm artifact, so the offline half is DONE and reusable. Base@4bit stays EXACT & FINAL: public 46/155, held 6/12, probe 8/30 — never re-measure it.
## HUMAN ACTION — CONFIRM THE ARM DEFINITION before spending another T4 session. If the intent was always "generate candidates with the sampled kernel", then R3-2t armed the wrong kernel and that is the single thing to fix.
## SESSION
clear code chat: YES — R3-2u committed clean, host green (531 passed / 0 failed), hermetic gate green (1294 passed / 6 deselected), STATE OK.
new brain chat:  YES — STATE self-sufficient (the arm result, the null-contrast finding, D67/D68 and the open gate are above; R3-2u numbers in RESULTS).
paste forward: nothing — this STATE plus the R3-2u RESULTS block carry the whole result. The next input is a DECISION about the arm, then a GPU run.
