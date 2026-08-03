# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS, commits. Guard: scripts/check_state.py. Vocab: DONE|IN_PROGRESS|NEXT|pending, one active.
Updated: 2026-08-04
Phase: RTLForge R3-2p — 4-BIT DETERMINISM SCREEN: STILL NOT CERTIFIED, AND RUN 2 DID NOT SCREEN. The frozen selector returned DETERMINISTIC_4BIT on run 1, but the audit reads PENDING_RERUN (rows indistinguishable from a copy, stack unrecorded) so the selection is PROVISIONAL. Run 2 was pushed with SCREEN_N baked to 0, ran the 352-row baseline instead, and was NOT ingested. base@4bit 0.297's status (EXACT & FINAL vs superseded by k=3 mean±SD) stays UNDECIDED.
Last unit: R3-2q-b — root cause (the matcher never broke; the push omitted SCREEN_N=30), marker rewrites now counted + read back, mode banner is line 1, writer refuses the baseline artifact, push-guard tests RUNNABLE (12 red -> 17 green); D62.

## Locked decisions — load-config confound, drift verdict, P1 form (read first)
R1c base public 0.381 was UNQUANTIZED float16; R3 generates AND evaluates 4-bit NF4 (D38), so pre-reg P1/P3 compared across load configs. D39: re-measure under the arm's load config — REFERENT moved 0.381/1.000 -> base@4bit Leg A, THRESHOLDS UNCHANGED (P1 p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20). Base LOCKED qwen2.5-coder-7b; R0 verifier oracle; seed by code (D40); D56 evals under R3_ARM_LOAD_CONFIG (double_quant=False). D58: the fp16 gap is NONDETERMINISM (verifier reproduces R1c bit-for-bit). D59: P1 is variance-aware, SELECTED by the screen, thresholds UNCHANGED in BOTH branches; supersedes D58's "n>=3 seeds" (greedy decode has no seed — the lever is replicate re-execution); retires BRANCH F. D60: ingest is HARD-FAIL/no-repair and an ABSENT screen is PENDING, never a default. D61: a screen whose rows cannot be told apart from a COPY, or whose stack is unrecorded, is PROVISIONAL — the selector's label is not a certification; reconstructing versions from the Leg A run/host/lockfile was considered and REJECTED (inference, not measurement).

## The baseline job — decode = frozen R1c greedy (do_sample=False, 1024); NO R3 number exists
- LEG A (referent): 4-bit NF4, 197 rows -> grade_base_4bit.json. public 0.297 (46/155) / held 0.500 (6/12) / probe 0.267 (8/30). Amends R1c float16 (0.381/1.000, preserved). SHA git-certified, unchanged through R3-2q-a.
- LEG B (check): fp16 public 50/155 (0.323) -> grade_base_fp16.json. Gap vs R1c 59/155 = run-to-run noise (D58).
- R2f within-dtype recompute STILL UNRUN (D54/D55): needs R2f eval under double_quant=False (~1.4h).

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base (FLOAT16 public 0.381/held 1.000); R2 SFT data (501 ex); R2e INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN, requires R2f re-eval).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2m pre-launch — load-config guard + amendment; seed by code; DERIVED load_config + R3_ARM_LOAD_CONFIG single source (D56); LEG A graded -> referent; LEG B reconstructed + graded (D57).
- [DONE] R3-2n/2n-a — drift forensics (regrade reproduced 59/155, identity 0.045 -> NONDETERMINISM_ONLY); session hygiene verdicts in report_back + STATE ## SESSION.
- [DONE] R3-2o PRE-REGISTRATION AMENDMENT — sft/eval/r3_p1_protocol.py holds the FROZEN selector + both protocols + the screen comparator; D59 recorded; SCREEN_N knob staged; NO R3 number.
- [IN_PROGRESS] R3-2p 4-BIT DETERMINISM SCREEN — run 1 ingested: 30/30 byte-identical -> DETERMINISTIC_4BIT in protocol_selected.json. R3-2q-a audit reads PENDING_RERUN (a=SCHEMA_INSUFFICIENT, d=MISSING_PROVENANCE; b/c PASS), so the selection is PROVISIONAL, the blocker stays OPEN and no consumer may read it. R3-2q-b: run 2 baked SCREEN_N=0 and ran the baseline; not ingested, referent sha UNCHANGED. Still needs a real hardened-kernel screen run.
- [pending] R3-2 candidate generation; R3-3 pairs + preference-train + verdict; R4; Paper.

## Open risks
- THE SCREEN IS STILL THE ONLY THING between here and a valid P1, and it is NOT discharged. The 30 rows are byte-identical to the Leg-A rows AT THE RAW LINE LEVEL and carry no per-run field, so `cp sft/data/r3_baseline_preds.jsonl` and a perfect deterministic rerun are the SAME file. Until a stamped, provenanced rerun exists, every single-run pass@1 (0.381/0.297/0.323) carries unmeasured variance and NO pairwise McNemar is valid. D59 stays pre-registration ONLY while no R3 number exists — do NOT generate candidates first.
- HELD-SPLIT POWER (n=12): 6/12 has 95% CI ~[0.25,0.75]; P3 (held drop<=1) WEAK. PRE-REGISTERED, UNCHANGED.
- D54: R2f within-dtype UNCERTIFIED (double_quant differs); R2f re-eval mandatory before any R2f claim.
- (RESOLVED R3-2q-b) The push-guard tests no longer depend on PATH order: they resolve Git Bash via GIT_BASH / known install paths and function-test each candidate, skipping with a reason if none works. Host is GREEN, 0 failed. The docker gate still needs a RUNNING Docker Desktop Linux engine (WSL2 backend).
- The hardened kernel has NEVER RUN on Kaggle: provenance block, row stamps and the dtype migration are host-tested against mocks only. The rerun below is also their first live exercise.

## NEXT ACTION
Run the HUMAN ACTION below, then one offline command audits it. INDEPENDENT_PROVENANCED + 30/30 -> referent 0.297 EXACT & FINAL, blocker closes, candidates next. INDEPENDENT_PROVENANCED + any divergence -> referent becomes k=3 mean±SD, blocker stays OPEN, escalate to k=3. Anything else -> rerun again; the audit is never softened and protocol_selected.json is never edited by hand.
## HUMAN ACTION — RERUN THE SCREEN, THIS TIME WITH SCREEN_N=30 (~16 min T4; produces NO R3 number)
Why again: run 1's rows cannot be told apart from a copy and named no stack; run 2 was pushed WITHOUT SCREEN_N=30, baked SCREEN_N=0, and spent ~1.75h regenerating the frozen baseline. Both are now fail-loud: the push states its mode and the run page says the path on line 1.
0) Host must be green first: `uv run --frozen pytest -q` -> 0 failed. If the push-guard tests SKIP, set GIT_BASH to your Git bash.exe and re-run; do not push against a skipped suite.
1) Push from the repo root in Git Bash; Kaggle Accelerator = GPU T4 x2. SCREEN_N=30 IS THE WHOLE POINT — omitting it is what happened last time:
     SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh
     SCREEN_N=30 PUSH=1 bash sft/kaggle/build_and_push.sh
   Before the upload, the script MUST print `[stage] SCREEN_N = 30   # SCREEN_N_LINE` and `[push] MODE: SCREEN_N=30 -> DETERMINISM SCREEN`. If you see `MODE: SCREEN_N=0 -> FULL BASELINE`, ABORT — that is run 2 repeating.
2) The run page's line 1 MUST read `[mode] SCREEN_N=30 path=screen kernel_script=kernel_r3_baseline.py run_id=<uuid>`, line 2 `[kernel] unit=R3-2d script=kernel_r3_baseline.py`. Any other `path=` means STOP. Then confirm ONE `[screen_env] {...}` line naming torch/transformers/accelerate/bitsandbytes/tokenizers/cuda/model_revision + the SAME run_id. No block, or a `SCREEN PROVENANCE UNRESOLVED` abort, means STOP and report — never hand-fill it.
3) Copy BOTH back: `/kaggle/working/r3_screen_preds.jsonl` -> `sft/data/r3_screen_preds.jsonl` (OVERWRITE the R3-2p file) and `/kaggle/working/r3_screen_env.json` -> `sft/runs/r3_baseline/screen_env.json`. Do NOT touch sft/data/r3_baseline_preds.jsonl.
4) Offline in the hermetic verifier (Git Bash), prefix EACH with `MSYS_NO_PATHCONV=1`:
     docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 python sft/eval/grade_r2f.py --preds sft/data/r3_screen_preds.jsonl --out sft/runs/r3_baseline/grade_screen_4bit.json --leg A
     docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 python sft/eval/r3_screen_ingest.py --ingest
     docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 python sft/eval/r3_screen_audit.py --audit
5) Paste all three outputs back. The AUDIT's OVERALL is the gate, not the ingest's label: only INDEPENDENT_PROVENANCED releases protocol_selected.json to a consumer. A copied file now reads COPY_SUSPECTED (the run stamps would match) — a hard stop, not a pass.
## SESSION
clear code chat: YES — R3-2q-a committed clean, host green apart from the 12 environmental push-guard tests, STATE OK.
new brain chat:  YES — STATE self-sufficient (NEXT + HUMAN ACTION verbatim; R3-2q-a numbers in RESULTS).
paste forward: nothing — this STATE + RESULTS carry what remains; the operator's hardened rerun is the missing input.
