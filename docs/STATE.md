# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS, commits. Guard: scripts/check_state.py. Vocab: DONE|IN_PROGRESS|NEXT|pending, one active.
Updated: 2026-08-03
Phase: RTLForge R3-2p — 4-BIT DETERMINISM SCREEN: INGEST BUILT, INPUT STILL MISSING. The one-command
offline path from screen file -> protocol selection now exists and is gated; the SCREEN FILE ITSELF
was never copied back, so classify_determinism has NOT run on data and NO protocol is selected.
base@4bit 0.297's status (EXACT & FINAL vs superseded by k=3 mean±SD) remains UNDECIDED.
Last unit: R3-2p — sft/eval/r3_screen_ingest.py (verify/identity/cross-check/select) + 30 tests + gate; D60; screen input ABSENT so no selection written; immutable shas UNCHANGED.

## Locked decisions — load-config confound, drift verdict, P1 form (read first)
R1c base public 0.381 was UNQUANTIZED float16; R3 generates AND evaluates 4-bit NF4 (D38), so pre-reg
P1/P3 compared across load configs. D39: re-measure under the arm's load config — REFERENT moved
0.381/1.000 -> base@4bit Leg A, THRESHOLDS UNCHANGED (P1 p<0.05, P2 breaks<=2, P3 held drop<=1,
P4 delta>=+0.20). Base LOCKED qwen2.5-coder-7b; R0 verifier oracle; seed by code (D40); D56 evals
under R3_ARM_LOAD_CONFIG (double_quant=False). D58: the fp16 gap is NONDETERMINISM (verifier
reproduces R1c bit-for-bit). D59: P1 is variance-aware, SELECTED by the screen, thresholds UNCHANGED
in BOTH branches; supersedes D58's "n>=3 seeds" (greedy decode has no seed — the lever is replicate
re-execution); retires BRANCH F. D60: ingest is HARD-FAIL/no-repair and an ABSENT screen is PENDING,
never a default — an invalid or missing screen must NEVER reach the classifier.

## The baseline job — decode = frozen R1c greedy (do_sample=False, 1024); NO R3 number exists
- LEG A (referent): 4-bit NF4, 197 rows -> grade_base_4bit.json. public 0.297 (46/155) / held 0.500 (6/12) / probe 0.267 (8/30). Amends R1c float16 (0.381/1.000, preserved). SHA git-certified, unchanged through R3-2p.
- LEG B (check): fp16 public 50/155 (0.323) -> grade_base_fp16.json. Gap vs R1c 59/155 = run-to-run noise (D58).
- R2f within-dtype recompute STILL UNRUN (D54/D55): needs R2f eval under double_quant=False (~1.4h).

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base (FLOAT16 public 0.381/held 1.000); R2 SFT data (501 ex); R2e INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN, requires R2f re-eval).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2m pre-launch — load-config guard + amendment; seed by code; DERIVED load_config + R3_ARM_LOAD_CONFIG single source (D56); LEG A graded -> referent; LEG B reconstructed + graded (D57).
- [DONE] R3-2n/2n-a — drift forensics (regrade reproduced 59/155, identity 0.045 -> NONDETERMINISM_ONLY); session hygiene verdicts in report_back + STATE ## SESSION.
- [DONE] R3-2o PRE-REGISTRATION AMENDMENT — sft/eval/r3_p1_protocol.py holds the FROZEN selector + both protocols + the screen comparator; D59 recorded; SCREEN_N knob staged; NO R3 number.
- [IN_PROGRESS] R3-2p 4-BIT DETERMINISM SCREEN — ingest/verify/identity/cross-check/select machinery built + gated (30 tests, D60). BLOCKED on the operator's screen file; no protocol selected yet.
- [pending] R3-2 candidate generation; R3-3 pairs + preference-train + verdict; R4; Paper.

## Open risks
- THE SCREEN IS STILL THE ONLY THING between here and a valid P1. Until it runs, every single-run
  pass@1 (0.381/0.297/0.323) carries unmeasured variance and NO pairwise McNemar is valid. D59 stays
  legitimate pre-registration ONLY while no R3 number exists — do NOT generate candidates first.
- HELD-SPLIT POWER (n=12): 6/12 has 95% CI ~[0.25,0.75]; P3 (held drop<=1) WEAK. PRE-REGISTERED, UNCHANGED.
- D54: R2f within-dtype UNCERTIFIED (double_quant differs); R2f re-eval mandatory before any R2f claim.
- Host suite needs Git Bash FIRST on PATH; if WSL's C:\Windows\system32\bash.EXE wins, the 12
  push-guard tests cannot start build_and_push.sh. Environmental, not a code regression.

## NEXT ACTION
R3-2p is NOT dischargeable from the code chat: it needs the operator's 30-row screen. Run the HUMAN
ACTION below, then a single offline command ingests it and writes the selection. DETERMINISTIC ->
referent 0.297 EXACT & FINAL, OPEN BLOCKER closes, candidates next. NONDETERMINISTIC -> referent
becomes k=3 mean±SD, blocker stays OPEN, escalate to k=3 before any candidate. Every future
generation run MUST record library versions (torch/transformers/accelerate/bitsandbytes/tokenizers/
CUDA + model revision).
## HUMAN ACTION — 4-BIT DETERMINISM SCREEN (the ONLY manual step; ~16 min T4; produces NO R3 number)
Why: nondeterminism is proven on the fp16 path only; the 4-bit path is UNMEASURED and P1's form turns on it. 30 tasks suffice — fp16 diverged on ~95% of tasks, so 30 rows detect that at >99.9%.
1) Push from the repo root in Git Bash; Kaggle Accelerator = GPU T4 x2. Read the echoed `SCREEN_N = 30   # SCREEN_N_LINE` before confirming; the run page's line 1 MUST be exactly `[kernel] unit=R3-2d script=kernel_r3_baseline.py`, else ABORT (wrong kernel page).
     SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh
     SCREEN_N=30 PUSH=1 bash sft/kaggle/build_and_push.sh
2) Copy `/kaggle/working/r3_screen_preds.jsonl` -> `sft/data/r3_screen_preds.jsonl` (a NEW file; do not touch sft/data/r3_baseline_preds.jsonl). Then, offline in the hermetic verifier (Git Bash), grade to a SEPARATE file and run the ingest — prefix BOTH with `MSYS_NO_PATHCONV=1`:
     docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 python sft/eval/grade_r2f.py --preds sft/data/r3_screen_preds.jsonl --out sft/runs/r3_baseline/grade_screen_4bit.json --leg A
     docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 python sft/eval/r3_screen_ingest.py --ingest
3) The ingest HARD-FAILS on any parity/row-count/split violation (D60) — that means RERUN the screen, not repair it. It writes screen_identity.json + protocol_selected.json and prints the label. 30/30 -> DETERMINISTIC_4BIT (Protocol a); ANY divergence -> NONDETERMINISTIC_4BIT (Protocol b), then repeat 1)-2) twice in FRESH Kaggle sessions under new names for the k=3 SD. Paste the output back — the label is read off the tool, never chosen by hand.
## SESSION
clear code chat: YES — R3-2p committed clean, host green + gate green, STATE OK, no FLAGS.
new brain chat:  YES — STATE self-sufficient (NEXT + HUMAN ACTION verbatim; R3-2p numbers in RESULTS).
paste forward: nothing — this STATE + RESULTS carry what remains; the operator's screen file is the missing input.
