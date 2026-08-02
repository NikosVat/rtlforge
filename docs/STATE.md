# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS, commits. Guard: scripts/check_state.py. Vocab: DONE|IN_PROGRESS|NEXT|pending, one active.
Updated: 2026-08-03
Phase: RTLForge R3-2p — 4-BIT DETERMINISM SCREEN QUEUED. P1's form is SELECTED by a screen (D59), not chosen by
fiat: DETERMINISTIC_4BIT -> Protocol (a) single-run McNemar exactly as pre-registered, referent 0.297 exact;
NONDETERMINISTIC_4BIT -> Protocol (b) k=3 replicates, majority-vote per task, referent mean+-SD, ~3x T4. NO P1-P4
THRESHOLD MOVES either way. The screen is the only step left and produces NO R3 number.
Last unit: R3-2o — FROZEN selector + both protocols + screen comparator (sft/eval/r3_p1_protocol.py); SCREEN_N knob; D59 recorded; immutable shas UNCHANGED; gate green.

## Locked decisions — load-config confound, drift verdict, P1 form (read first)
R1c base public 0.381 was UNQUANTIZED float16; R3 generates AND evaluates 4-bit NF4 (D38), so pre-reg P1/P3
compared across load configs. D39: re-measure under the arm's load config — REFERENT moved 0.381/1.000 ->
base@4bit Leg A, THRESHOLDS UNCHANGED (P1 p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20). Base LOCKED
qwen2.5-coder-7b; R0 verifier oracle; seed by code (D40); D56 evals under R3_ARM_LOAD_CONFIG (double_quant=False).
D58: the fp16 gap is NONDETERMINISM (verifier reproduces R1c bit-for-bit). D59: P1 is variance-aware, SELECTED by
the screen, thresholds UNCHANGED in BOTH branches; supersedes D58's "n>=3 seeds" (greedy decode has no seed — the
lever is replicate re-execution); retires BRANCH F (R1c library versions unrecorded, so no version probe exists).

## The baseline job — decode = frozen R1c greedy (do_sample=False, 1024); NO R3 number exists
- LEG A (referent): 4-bit NF4, 197 rows -> grade_base_4bit.json. public 0.297 (46/155) / held 0.500 (6/12) / probe 0.267 (8/30). Amends R1c float16 (0.381/1.000, preserved). SHA git-certified, unchanged through R3-2o.
- LEG B (check): fp16 public 50/155 (0.323) -> grade_base_fp16.json. Gap vs R1c 59/155 = run-to-run noise (D58).
- R2f within-dtype recompute STILL UNRUN (D54/D55): needs R2f eval under double_quant=False (~1.4h).

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base (FLOAT16 public 0.381/held 1.000); R2 SFT data (501 ex); R2e INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN, requires R2f re-eval).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2m pre-launch — load-config guard + amendment; seed by code; DERIVED load_config + R3_ARM_LOAD_CONFIG single source (D56); LEG A graded -> referent; LEG B reconstructed + graded (D57).
- [DONE] R3-2n/2n-a — drift forensics (regrade reproduced 59/155, identity 0.045 -> NONDETERMINISM_ONLY); session hygiene verdicts in report_back + STATE ## SESSION.
- [DONE] R3-2o PRE-REGISTRATION AMENDMENT — sft/eval/r3_p1_protocol.py holds the FROZEN selector + both protocols + the screen comparator; D59 recorded; SCREEN_N knob staged; gate green; NO R3 number.
- [NEXT] R3-2p 4-BIT DETERMINISM SCREEN — 30-row leg-A rerun + offline sha compare; its label SELECTS Protocol (a) or (b). Then, and only then, candidate generation resumes.
- [pending] R3-2 candidate generation; R3-3 pairs + preference-train + verdict; R4; Paper.

## Open risks
- The screen is the ONLY thing between here and a valid P1: until it runs, every single-run pass@1
  (0.381/0.297/0.323) carries unmeasured variance and NO pairwise McNemar is valid. D59 is legitimate
  pre-registration ONLY while no R3 number exists — `r3_p1_protocol.py --check` FAILS the moment any R3 arm output appears, so do NOT generate candidates before the screen is graded.
- HELD-SPLIT POWER (n=12): 6/12 has 95% CI ~[0.25,0.75]; P3 (held drop<=1) WEAK. PRE-REGISTERED, UNCHANGED.
- D54: R2f within-dtype UNCERTIFIED (double_quant differs); R2f re-eval mandatory before any R2f claim.

## NEXT ACTION
R3-2p: run the HUMAN ACTION screen below, grade it offline, record the selected protocol. DETERMINISTIC -> P1
proceeds single-run, referent 0.297 exact, OPEN BLOCKER closes. NONDETERMINISTIC -> escalate the same screen to
k=3 (2 more sessions) for the SD and re-plan the R3 budget at ~3x. Every future generation run MUST record library versions (torch/transformers/accelerate/bitsandbytes/tokenizers/CUDA + model revision).
## HUMAN ACTION — 4-BIT DETERMINISM SCREEN (the ONLY manual step; ~16 min T4; produces NO R3 number)
Why: nondeterminism is proven on the fp16 path only; the 4-bit path is UNMEASURED and P1's form turns on it. 30 tasks suffice — fp16 diverged on ~95% of tasks, so 30 rows detect that at >99.9%.
1) Push from the repo root in Git Bash; Kaggle Accelerator = GPU T4 x2. Read the echoed `SCREEN_N = 30   # SCREEN_N_LINE` before confirming; the run page's line 1 MUST be exactly `[kernel] unit=R3-2d script=kernel_r3_baseline.py`, else ABORT (wrong kernel page).
     SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh
     SCREEN_N=30 PUSH=1 bash sft/kaggle/build_and_push.sh
2) Copy `/kaggle/working/r3_screen_preds.jsonl` -> `sft/data/r3_screen_preds.jsonl` (a NEW file; do not touch sft/data/r3_baseline_preds.jsonl). Then, offline in the hermetic verifier (Git Bash), grade to a SEPARATE file and compare per-task generated TEXT sha256 — prefix BOTH commands with `MSYS_NO_PATHCONV=1`:
     docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 python sft/eval/grade_r2f.py --preds sft/data/r3_screen_preds.jsonl --out sft/runs/r3_baseline/grade_screen_4bit.json --leg A
     docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 python sft/eval/r3_p1_protocol.py --screen sft/data/r3_screen_preds.jsonl
3) 30/30 byte-identical -> DETERMINISTIC_4BIT (Protocol a); ANY divergence -> NONDETERMINISTIC_4BIT (Protocol b), then repeat 1)-2) twice in FRESH Kaggle sessions under new names for the k=3 SD. Paste both outputs back — the label is read off the tool, never chosen by hand.
## SESSION
clear code chat: YES — R3-2o committed clean, host green + gate green, STATE OK, no FLAGS.
new brain chat:  YES — STATE self-sufficient (NEXT + HUMAN ACTION verbatim; R3-2o numbers in RESULTS).
paste forward: nothing — this STATE + RESULTS carry what R3-2p needs; the screen output is the new input.
