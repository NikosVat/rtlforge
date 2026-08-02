# STATE — grounded-hw-llm  (paste THIS + ORCHESTRATOR.md to resume planning; self-contained)
SYSTEM: repo self-maintains via CLAUDE.md — reads this, works, rewrites it + appends RESULTS/DECISIONS,
commits. Guard: scripts/check_state.py. Vocab: DONE|IN_PROGRESS|NEXT|pending, one active.
Updated: 2026-08-03
Phase: RTLForge R3-2p — 4-BIT DETERMINISM SCREEN QUEUED. The P1 amendment (D59) is written and FROZEN:
P1's form is now SELECTED by a screen, not chosen by fiat. DETERMINISTIC_4BIT -> Protocol (a) single-run
McNemar exactly as pre-registered, referent 0.297 exact; NONDETERMINISTIC_4BIT -> Protocol (b) k=3
replicates, majority-vote per task, referent = mean±SD, ~3x T4. NO P1–P4 THRESHOLD MOVES either way.
Only the screen (HUMAN ACTION) is outstanding; it produces NO R3 number and no candidates exist.
Last unit: R3-2o — sft/eval/r3_p1_protocol.py (FROZEN selector + both protocols + screen comparator);
SCREEN_N knob in kernel_r3_baseline.py; D59 recorded; immutable shas UNCHANGED; gate green.

## Locked decisions — load-config confound + drift verdict + P1 form (read first)
R1c measured base public pass@1=0.381 UNQUANTIZED float16; R3 generates AND evaluates 4-bit NF4 (D38), so
pre-reg P1/P3 compared across load configs (quant confound). Fix D39: re-measure baseline under the arm's
load config; REFERENT amended before any R3 number. THRESHOLDS UNCHANGED (P1 McNemar p<0.05, P2 breaks<=2,
P3 held drop<=1, P4 delta>=+0.20) — only the referent moved: 0.381/1.000 -> base@4bit Leg A. Base LOCKED
qwen2.5-coder-7b; R0 verifier oracle; seed by code (D40). D56: R3-3 evals under R3_ARM_LOAD_CONFIG
(double_quant=False). D58: fp16 gap is NONDETERMINISM (verifier reproduces R1c bit-for-bit). D59: P1 is
variance-aware, SELECTED by the 4-bit screen; thresholds UNCHANGED in both branches; supersedes D58's
"n>=3 seeds" (greedy decode exposes no seed — the lever is replicate re-execution); retires BRANCH F.

## The baseline job — decode = frozen R1c greedy (do_sample=False, 1024); NO R3 number exists
- LEG A (referent): 4-bit NF4, 197 rows -> grade_base_4bit.json. public 0.297 (46/155) / held 0.500 (6/12)
  / probe 0.267 (8/30). Amends R1c float16 (0.381/1.000, preserved). SHA git-certified, unchanged R3-2o.
- LEG B (check): fp16 public 155 (device_map=auto) 50/155 (0.323) -> grade_base_fp16.json. Gap = noise.
- R2f within-dtype recompute STILL UNRUN (D54/D55): needs R2f eval under double_quant=False (~1.4h).

## Gates
- [DONE] Phase0..R2 — R0 verifier; R1 base (FLOAT16 public 0.381/held 1.000); R2 SFT data (501 ex); R2e
  INERT; R2f fork CLOSED NEGATIVE (cross-dtype; within-dtype recompute UNRUN, requires R2f re-eval).
- [DONE] R3-1 preference MACHINERY (pool, build_pairs, FROZEN r3_verdict UNRUN, kernel_r3, probe).
- [DONE] R3-2a..2l pre-launch — load-config guard + amendment; seed by code; double_quant knob + DERIVED
  load_config + R3_ARM_LOAD_CONFIG single source (D56). GRADE LEG A -> base@4bit referent.
- [DONE] R3-2d/2m — LEG B produced + reconstructed (D57); grade leg B + leg A control (46/155,6/12,8/30).
- [DONE] R3-2n DRIFT FORENSICS — P0 regrade 59/155 reproduced, identity 0.045, verdict NONDETERMINISM_ONLY.
- [DONE] R3-2n-a SESSION HYGIENE — report_back/STATE ## SESSION verdicts (session_hygiene.py).
- [DONE] R3-2o PRE-REGISTRATION AMENDMENT — sft/eval/r3_p1_protocol.py holds the FROZEN selector + both
  protocols + the screen comparator; D59 recorded; SCREEN_N knob staged; gate green; NO R3 number.
- [NEXT] R3-2p 4-BIT DETERMINISM SCREEN — 30-row leg-A rerun + offline sha compare; its label SELECTS
  Protocol (a) or (b). Then, and only then, candidate generation resumes.
- [pending] R3-2 candidate generation; R3-3 pairs + preference-train + verdict; R4; Paper.

## Open risks
- The screen is the ONLY thing standing between here and a valid P1. Until it runs, every single-run
  pass@1 (0.381/0.297/0.323) carries unmeasured variance and NO pairwise McNemar is valid. D59 is
  legitimate pre-registration ONLY while no R3 number exists — `r3_p1_protocol.py --check` FAILS the
  moment any R3 arm output appears, so do not generate candidates before the screen is graded.
- HELD-SPLIT POWER (n=12): 6/12 has 95% CI ~[0.25,0.75]; P3 (held drop<=1) WEAK. PRE-REGISTERED, UNCHANGED.
- D54: R2f within-dtype UNCERTIFIED (double_quant differs); R2f re-eval mandatory before any R2f claim.

## NEXT ACTION
R3-2p: run the HUMAN ACTION screen below, then grade it offline and record the selected protocol. If
DETERMINISTIC_4BIT, P1 proceeds single-run with referent 0.297 exact and the OPEN BLOCKER closes; if
NONDETERMINISTIC_4BIT, escalate the SAME screen to k=3 (2 more sessions) to estimate SD and re-plan the
R3 budget at ~3x. Every future generation run MUST record library versions (torch/transformers/accelerate/
bitsandbytes/tokenizers/CUDA + model revision) so a repeat is distinguishable from GENERATION_DRIFT.
## HUMAN ACTION — 4-BIT DETERMINISM SCREEN (the ONLY manual step; ~16 min T4; produces NO R3 number)
Why: nondeterminism is proven on the fp16 path only; the 4-bit R3 path is UNMEASURED and P1's form turns
on it. 30 tasks suffice — fp16 diverged on ~95% of tasks, so 30 rows detect that at >99.9%.
1) Push (repo root, Git Bash). Smoke first, then the screen build; Accelerator = GPU T4 x2:
     SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh
     SCREEN_N=30 PUSH=1 bash sft/kaggle/build_and_push.sh
   Read the echoed `SCREEN_N = 30   # SCREEN_N_LINE` before confirming; the run page's line 1 must be
   exactly `[kernel] unit=R3-2d script=kernel_r3_baseline.py`, else ABORT (wrong kernel page).
2) Copy back `/kaggle/working/r3_screen_preds.jsonl` -> `sft/data/r3_screen_preds.jsonl` (a NEW file —
   do not touch sft/data/r3_baseline_preds.jsonl).
3) Offline, in the hermetic verifier (Git Bash). Grade to a SEPARATE file, then compare TEXT sha256:
     MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 \
       python sft/eval/grade_r2f.py --preds sft/data/r3_screen_preds.jsonl \
       --out sft/runs/r3_baseline/grade_screen_4bit.json --leg A
     MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 \
       python sft/eval/r3_p1_protocol.py --screen sft/data/r3_screen_preds.jsonl
   30/30 byte-identical -> DETERMINISTIC_4BIT (Protocol a). ANY divergence -> NONDETERMINISTIC_4BIT
   (Protocol b): repeat 1)-2) twice more in FRESH Kaggle sessions, saving rep2/rep3 under new names, for
   the k=3 SD. Paste both outputs back; the label is read off the tool, never chosen by hand.
## SESSION
clear code chat: YES — R3-2o committed clean, host 334 passed + gate green, STATE OK, no FLAGS.
new brain chat:  YES — STATE self-sufficient (NEXT ACTION + HUMAN ACTION verbatim; R3-2o in RESULTS).
paste forward: nothing — this STATE + RESULTS carry every number R3-2p needs; the screen output is new.
