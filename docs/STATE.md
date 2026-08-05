# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS, commits. Guard: scripts/check_state.py. Vocab: DONE|IN_PROGRESS|NEXT|pending, one active.
Updated: 2026-08-06
Phase: RTLForge R3-2 CANDIDATE GENERATION — **ARMED, NOT RUN.** The unit is now correctly scoped: R3-2's arm is CANDIDATE GENERATION (sampled k=8 over the R3-1 training pool), an INPUT to R3-3 pair building — never scored by P1–P4 (D70). The sampled kernel, the pre-registered contract, the ingest with an ENGAGEMENT gate, the byte freeze and the proof that build_pairs consumes the artifact all exist and are green. What is missing is one T4 session. The gate stays open until candidates exist.
Last unit: R3-2v — pre-registered the candidate contract, PROVED R3-3 consumes it, armed the sampled kernel. Offline; no GPU, no P1–P4 file touched, no R3 number produced.

## Locked decisions — load-config confound, drift verdict, P1 form, and what R3-2 actually is (read first)
R1c base public 0.381 was UNQUANTIZED float16; R3 generates AND evaluates 4-bit NF4 (D38), so pre-reg P1/P3 compared across load configs. D39: re-measure under the arm's load config — REFERENT moved 0.381/1.000 -> base@4bit Leg A, THRESHOLDS UNCHANGED (P1 p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20). Base LOCKED qwen2.5-coder-7b; R0 verifier oracle; seed by code (D40); D56 evals under R3_ARM_LOAD_CONFIG (double_quant=False). D58: the fp16 gap is NONDETERMINISM. D59: P1 is variance-aware, SELECTED by the screen, thresholds UNCHANGED in BOTH branches. D60: ingest is HARD-FAIL/no-repair. D61: an untellable-from-a-copy screen is PROVISIONAL. D63: copy-check v2 (stamps read SCREEN-SIDE). D64: the screen is CERTIFIED, referent FINAL. D65: load-config parity is read from the PREDS rows. D66: contracts are frozen BEFORE the data. D67: the freeze is pinned BY BYTES. D68: the R3-2t arm was a base re-execution, so P1–P4's CLOSE is a null contrast.
**D70: R3-2's arm is CANDIDATE GENERATION — sampled k=8 over the R3-1 training pool, an INPUT to R3-3. Never scored by P1–P4, never in the referent contrast. D71: the P1–P4 arm is the PREFERENCE-TRAINED model's frozen greedy decode over LEG_A_SPLITS; it cannot exist before R3-3 trains, so the P1–P4 contrast gate MOVES from R3-2 to R3-3, and R3-2u's CLOSE is retained as a PIPELINE POSITIVE CONTROL only. D72: every generation artifact must pass a PRE-REGISTERED ENGAGEMENT CHECK before any verdict is computed on it. D73: INQ_MAX stays 12.**

## The baseline job — decode = frozen R1c greedy (do_sample=False, 1024); the R3-2t arm was base, re-run
- LEG A (referent): 4-bit NF4, 197 rows -> grade_base_4bit.json. public **0.297 (46/155) EXACT & FINAL** / held 0.500 (6/12) / probe 0.267 (8/30). Amends R1c float16 (0.381/1.000, preserved, ADVISORY-ONLY). sha256 9c3988bb.., UNCHANGED through R3-2v.
- LEG B (check): fp16 public 50/155 (0.323) -> grade_base_fp16.json. ADVISORY-ONLY; never enters P1-P4.
- ARM (R3-2u): 197 rows, run_id 8e5b435b, grade byte-identical to base. A PIPELINE POSITIVE CONTROL (D71), not a hypothesis test: contract proven end to end, 4-bit determinism extended n=30 -> n=197.
- CANDIDATES (R3-2v, PENDING a session): sampled k=8 over 82 pool problems = 656 completions, ~6.67h of the 6.75h ceiling. NOT graded, NOT compared to the referent, no R3 number.
- R2f within-dtype recompute STILL UNRUN (D54/D55): ~1.4h; headroom after the candidate run is 0.93h, so it MAY co-schedule. Not scheduled.

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base (FLOAT16 public 0.381/held 1.000); R2 SFT data (501 ex); R2e INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN).
- [DONE] R3-1 preference MACHINERY (pool 350, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2m pre-launch — load-config guard + amendment; seed by code; DERIVED load_config + R3_ARM_LOAD_CONFIG single source (D56); LEG A graded -> referent; LEG B reconstructed + graded (D57).
- [DONE] R3-2n/2n-a — drift forensics (regrade reproduced 59/155, identity 0.045 -> NONDETERMINISM_ONLY); session hygiene verdicts in report_back + STATE ## SESSION.
- [DONE] R3-2o PRE-REGISTRATION AMENDMENT — frozen selector + both protocols + the screen comparator; D59; SCREEN_N knob staged.
- [DONE] R3-2p/2q-a/2q-b screen machinery — ingest + frozen selector; the 4-check audit; push wiring root-caused and made fail-loud (D61, D62).
- [DONE] R3-2r/R3-2s 4-BIT DETERMINISM SCREEN — SCREEN_N=30 CERTIFIED by copy-check v2: INDEPENDENT_PROVENANCED, DETERMINISTIC_4BIT 30/30. Blocker CLOSED, referent FINAL (D63, D64).
- [DONE] R3-2t/2t-a ARM THE GENERATION — arm contract pre-registered alone (4ce8163), evaluator frozen against it (D65, D66); the ## HUMAN ACTION operator guide rendered + guarded (D69).
- [DONE] R3-2u INGEST + GRADE + EVALUATE THE ARM — all four artifacts conform; frozen evaluator run UNMODIFIED -> CLOSE. Freeze repaired and pinned (D67). Reclassified by D71 as a positive control.
- [DONE] R3-2v ARM THE SAMPLED KERNEL — contamination audit clean; POOL_CAP=82 pinned from measured wall-clock; candidate contract pre-registered; the sampled kernel + row module + CAND=1 push; 9-check ingest with the ENGAGEMENT gate; build_pairs CONSUMPTION PROVEN on real pool problems under the R0 verifier; second byte-freeze registry wired into check_state (D70-D73).
- [NEXT] R3-2 CANDIDATE GENERATION — STILL OPEN. Everything offline is built and green; no candidate row exists. Needs ONE T4 session (## HUMAN ACTION), then ingest.
- [pending] R3-3 pairs + preference-train + THE P1–P4 CONTRAST (moved here by D71); R4; Paper.

## Open risks
- **THE P1–P4 CONTRAST HAS NOT BEEN RUN.** R3-2u's CLOSE is a null contrast on a base re-execution (D68) and is now labelled a pipeline positive control (D71). Nothing has been tested about preference training. Do NOT present it as a result.
- **THE ENGAGEMENT GATE IS UNEXERCISED ON REAL DATA.** It fires correctly on fixtures (9/9 named checks fail loud), but no sampled artifact exists yet. If the real run comes back SAMPLING_NOT_ENGAGED, that is a finding about the decode path, not a reason to relax the threshold — it is pre-registered.
- **THE POOL IS CAPPED AT 82 of 350 (23%).** The budget ceiling, not a methodological choice. The selection is a code-seeded shuffle (seed 20260806) pinned by sha, so it is not cherry-picked — but any claim about pool coverage must say 82, and the remaining 268 problems need further sessions.
- The candidate seed is `SAMPLING_SEED + sample_idx`, NOT a per-problem derivation: validate_candidates pins the seed to the pre-registered sampled band, and the contract bent to the consumer. Recorded in the contract; do not "fix" it into a band violation. The R3-2p screen's pip freeze was likewise WRITTEN but never copied back — do not cite a pip freeze the repo does not hold.
- **FROZEN FILES CAN DRIFT SILENTLY — one did.** 6e412c6 edited two frozen files comment-only and nothing noticed for three units. TWO registries are now pinned and both are checked by check_state.py (D67 + R3-2v). v2 check 5 (COPY_INDISTINGUISHABLE) stays UNREACHABLE-but-KEPT, as the guard that survives an order change.
- HELD-SPLIT POWER (n=12): 6/12 has 95% CI ~[0.25,0.75]; P3 (held drop<=1) WEAK. PRE-REGISTERED, UNCHANGED.
- D54: R2f within-dtype UNCERTIFIED (double_quant differs); R2f re-eval mandatory before any R2f claim.
- The gate runs the WHOLE suite in the hermetic image with NO path-level skip list. Six tests at five `host_only` marker sites are deselected, each naming the import the minimal R0 image lacks; two further tests skip in-container (scipy absent; a screen-state conditional). Enumerable via `grep -rn host_only tests/`.

## NEXT ACTION
RUN THE CANDIDATE SESSION (## HUMAN ACTION below), then ingest it offline. Everything else is done: `python scripts/r3_cand_ingest.py --strict` validates the copied-back artifacts against the frozen contract with no edits, and `sft.pref.build_pairs` is proven to consume the row shape on real pool problems under the R0 verifier. After a clean ingest, R3-3 builds pairs and preference-trains; ONLY THEN does a P1–P4 arm exist (D71). Do not grade the candidates, do not compare them to the referent, and do not compute an R3 number from them. base@4bit stays EXACT & FINAL: public 46/155, held 6/12, probe 8/30 — never re-measure it.
## HUMAN ACTION — Push, run, and pull back the SAMPLED CANDIDATES (one T4 session, ~6.7h of a 9.0h budget)
1. PUSH the candidate kernel (CAND is BAKED into the staged kernel, not an env var), then on Kaggle: Save & Run All, GPU T4 x2.
   cmd:      CAND=1 PUSH=1 bash sft/kaggle/build_and_push.sh
   expect:   staging prints `[stage] CAND = True   # CAND_FLAG_LINE`, `MODE: CAND`, then `[push] readback OK`
   if not:   if the CAND line is missing the push ABORTS — never force past it; STOP and report the staging log
2. COPY BACK all four from the Kaggle Output tab; keep the session OPEN until all four are pulled:
     r3_cand_preds.jsonl  -> sft/data/r3_cand_preds.jsonl
     r3_cand_env.json     -> sft/runs/r3_cand/cand_env.json
     r3_cand_banner.txt   -> sft/runs/r3_cand/cand_banner.txt
     pip_freeze.txt       -> sft/runs/r3_cand/cand_pip_freeze.txt   (CONTRACTUAL: its absence invalidates the run)
   cmd:      ls -l sft/data/r3_cand_preds.jsonl sft/runs/r3_cand/cand_env.json sft/runs/r3_cand/cand_banner.txt sft/runs/r3_cand/cand_pip_freeze.txt
   expect:   all four listed, each non-zero size
   if not:   a missing/empty file means the download did not land — re-pull it; do NOT close the Kaggle session first
3. VERIFY the landed candidates before any offline ingest: 82 problems x k=8 = 656 rows.
   cmd:      test $(grep -c . sft/data/r3_cand_preds.jsonl) -eq 656 && echo ROWS_OK
   expect:   ROWS_OK, and the run page's `[engagement] ... "ok": true` line
   if not:   STOP — a count != 656 is a truncated run or a partial pull; report the counts, do not ingest
DONE WHEN: all four candidate artifacts sit in the repo non-empty and r3_cand_preds.jsonl has 656 rows; `python scripts/r3_cand_ingest.py --strict` then runs offline with no GPU.
## SESSION
clear code chat: YES — R3-2v committed clean, host green (611 passed / 0 failed), hermetic gate green (1375 passed / 2 skipped / 6 deselected), STATE OK with BOTH freeze registries active.
new brain chat:  YES — STATE self-sufficient (D70-D73, the reclassified R3-2u result, the 82-problem cap and the candidate HUMAN ACTION are above; R3-2v numbers in RESULTS).
paste forward: nothing — this STATE plus the R3-2v RESULTS block carry the whole result. The recurring r2f_reverify_audit.json dirty flag was ROOT-CAUSED (the gate mounts the repo read-write and an EDA test re-emitted it every run) and fixed opt-in; a full gate run now leaves the tree clean. The next input is a GPU session.
