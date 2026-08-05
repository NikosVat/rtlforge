# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS, commits. Guard: scripts/check_state.py. Vocab: DONE|IN_PROGRESS|NEXT|pending, one active.
Updated: 2026-08-05
Phase: RTLForge R3-2 CANDIDATE GENERATION — **ARMED, AWAITING THE T4 RUN**. The screen stays CERTIFIED (audit re-run once under a pre-declared allowlist: only `note` moved, verdict INDEPENDENT_PROVENANCED / DETERMINISTIC_4BIT 30/30 UNCHANGED). The arm artifact contract (D66) and the P1–P4 evaluator are FROZEN before any arm row exists; the kernel is push-ready. base@4bit public 0.297 (46/155) EXACT & FINAL (D64). Nothing left to decide — the next input is a GPU run.
Last unit: R3-2t — audit note repaired under an allowlist declared from code BEFORE the re-run; BRAIN INQUIRIES channel installed; arm contract + P1–P4 evaluator pre-registered and frozen; kernel armed (ARM baked, not pushed). No GPU work.

## Locked decisions — load-config confound, drift verdict, P1 form (read first)
R1c base public 0.381 was UNQUANTIZED float16; R3 generates AND evaluates 4-bit NF4 (D38), so pre-reg P1/P3 compared across load configs. D39: re-measure under the arm's load config — REFERENT moved 0.381/1.000 -> base@4bit Leg A, THRESHOLDS UNCHANGED (P1 p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20). Base LOCKED qwen2.5-coder-7b; R0 verifier oracle; seed by code (D40); D56 evals under R3_ARM_LOAD_CONFIG (double_quant=False). D58: the fp16 gap is NONDETERMINISM. D59: P1 is variance-aware, SELECTED by the screen, thresholds UNCHANGED in BOTH branches. D60: ingest is HARD-FAIL/no-repair. D61: an untellable-from-a-copy screen is PROVISIONAL. D63: copy-check v2 (stamps read SCREEN-SIDE). D64: the screen is CERTIFIED, referent FINAL. **D65: arm load-config parity is read from the PREDS rows — grade_base_4bit.json records NO load_config and is sha-pinned. D66: the arm contract + P1–P4 evaluator are frozen BEFORE the data; the evaluator DEFINES NOTHING.**

## The baseline job — decode = frozen R1c greedy (do_sample=False, 1024); NO R3 number exists
- LEG A (referent): 4-bit NF4, 197 rows -> grade_base_4bit.json. public **0.297 (46/155) EXACT & FINAL** / held 0.500 (6/12) / probe 0.267 (8/30). Amends R1c float16 (0.381/1.000, preserved, ADVISORY-ONLY). SHA git-certified 00cdef9e.., UNCHANGED through R3-2t.
- LEG B (check): fp16 public 50/155 (0.323) -> grade_base_fp16.json. ADVISORY-ONLY; never enters P1-P4.
- R2f within-dtype recompute STILL UNRUN (D54/D55): needs R2f eval under double_quant=False (~1.4h).

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base (FLOAT16 public 0.381/held 1.000); R2 SFT data (501 ex); R2e INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2m pre-launch — load-config guard + amendment; seed by code; DERIVED load_config + R3_ARM_LOAD_CONFIG single source (D56); LEG A graded -> referent; LEG B reconstructed + graded (D57).
- [DONE] R3-2n/2n-a — drift forensics (regrade reproduced 59/155, identity 0.045 -> NONDETERMINISM_ONLY); session hygiene verdicts in report_back + STATE ## SESSION.
- [DONE] R3-2o PRE-REGISTRATION AMENDMENT — frozen selector + both protocols + the screen comparator; D59; SCREEN_N knob staged.
- [DONE] R3-2p/2q-a/2q-b screen machinery — ingest + frozen selector; the 4-check audit; push wiring root-caused and made fail-loud (D61, D62).
- [DONE] R3-2r/R3-2s 4-BIT DETERMINISM SCREEN — hardened SCREEN_N=30 run CERTIFIED by copy-check v2: INDEPENDENT_PROVENANCED, DETERMINISTIC_4BIT 30/30. Blocker CLOSED, referent FINAL (D63, D64).
- [DONE] R3-2t ARM THE GENERATION (no GPU) — stale audit note repaired under an allowlist derived from code and committed FIRST (c66d25c); only `note` moved, verdict UNCHANGED. BRAIN INQUIRIES channel. Arm contract pre-registered alone (4ce8163) and the P1–P4 evaluator frozen against it (D65, D66). Kernel armed, ARM baked, NOT pushed.
- [NEXT] R3-2 CANDIDATE GENERATION — the first R3 number. One operator command, then copy back four artifacts and grade offline.
- [pending] R3-3 pairs + preference-train + verdict; R4; Paper.

## Open risks
- **DISTINGUISHABLE IS NOT PROOF FROM FILE CONTENT ALONE.** A `cp` of Leg A with stamps bolted on afterwards is BYTE-FOR-BYTE what a deterministic rerun produces, so no in-file rule separates them. The release rests on evidence produced OUTSIDE the rows: run_id 919b73d2 on all 30 rows, screen_env.json's 11 MEASURED keys, the Kaggle mode banner, and that session's pip freeze. **The same caveat now binds the ARM in writing (spec section 8).** Proof pinned in tests/test_r3_screen_copycheck_v2.py. Do not overstate the claim in the paper.
- **The R3-2p screen's pip_freeze.txt was WRITTEN but never copied back**, so the repo holds no copy — one of the three out-of-file legs is missing for the SCREEN (statement 7, screen_skiplist.json). The verdict does not turn on it (run_id + env keys + banner carry it), but do not cite a pip freeze the repo does not hold. For the ARM the copy-back is contractual, not a courtesy.
- v2 check 5 (COPY_INDISTINGUISHABLE) is provably UNREACHABLE under the frozen order (checks 1 and 4 pre-empt it). KEPT deliberately as the guard that survives an order change.
- HELD-SPLIT POWER (n=12): 6/12 has 95% CI ~[0.25,0.75]; P3 (held drop<=1) WEAK. PRE-REGISTERED, UNCHANGED.
- D54: R2f within-dtype UNCERTIFIED (double_quant differs); R2f re-eval mandatory before any R2f claim.
- The gate runs the WHOLE suite in the hermetic image with NO path-level skip list. Six tests at five `host_only` marker sites are deselected, each naming the import the minimal R0 image lacks (pydantic_settings, yaml, ruff); all six are GREEN on host. Enumerable via `grep -rn host_only tests/`.

## NEXT ACTION
R3-2 CANDIDATE GENERATION — run the ARM on Kaggle T4 x2. ONE command: `ARM=1 PUSH=1 bash sft/kaggle/build_and_push.sh`. The staging log MUST show `[stage] ARM = True   # ARM_FLAG_LINE` or the push aborts. Copy back FOUR artifacts (sft/kaggle/R3_RUN.md, "THE ARM RUN"): `r3_arm_preds.jsonl` -> sft/data/, and `r3_arm_env.json` / `r3_arm_banner.txt` / `pip_freeze.txt` -> sft/runs/r3_baseline/ (arm_env.json, arm_banner.txt, arm_pip_freeze.txt) — the last three are the independence evidence, not paperwork. Then grade OFFLINE to sft/runs/r3_baseline/grade_arm_4bit.json and run `python scripts/r3_p1p4.py --arm-preds ... --arm-grade ... --out sft/runs/r3/r3_p1p4.json`. It refuses a non-conforming artifact as SCHEMA_INSUFFICIENT and refuses unless the base still reads 46/155, 6/12, 8/30. Compare against base@4bit public 0.297 (46/155), held 0.500 (6/12), probe 0.267 (8/30) — EXACT & FINAL, do not re-measure.
## HUMAN ACTION — RUN THE ARM. One Kaggle T4 x2 session (~1.75h, the 197-row leg-A shape). Everything offline is already frozen and green; nothing else is pending a decision.
## SESSION
clear code chat: YES — R3-2t committed clean, host green (500 passed / 0 failed), hermetic gate green (1263 passed / 6 deselected), STATE OK.
new brain chat:  YES — STATE self-sufficient (the certified audit, the two pre-registration commits, D65/D66 and the arm run command are above; R3-2t numbers in RESULTS).
paste forward: nothing — this STATE plus the R3-2t RESULTS block carry the whole result. The next input is a GPU run, not a decision.
