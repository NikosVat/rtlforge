# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-29
Phase: RTLForge R2 SFT (Fork A) — R2f-2 corpus mix + PRE-REGISTERED verdict FROZEN & committed; R2f-3 human Kaggle retrain + grade NEXT

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [DONE] RTLForge R2 SFT run (R2e) — CONCLUDED INERT (3ep 0.368, 2ep 0.355 < base 0.381; not a passing baseline)
- [DONE] RTLForge R2 decision fork (R2e-8) — operator picked A (programmatic sequential-corpus SFT iteration)
- [DONE] RTLForge R2f-1 programmatic sequential corpus — sft/gen/seqgen.py + 300-item verifier-admitted pool
- [DONE] RTLForge R2f-1b gate audit — re-verify proven REAL and FALSIFIABLE (pool unchanged)
- [DONE] RTLForge R2f-2 corpus mix + frozen grading/verdict — train_r2f.jsonl (771), r2f_probe.jsonl (30),
  grade_r2f + r2f_verdict (W1-W4) committed BEFORE any R2f number; frozen both_fail-seq target (91/61)
- [NEXT] RTLForge R2 corpus retrain + grade (R2f-3) — human Kaggle 2ep on train_r2f, grade offline, run verdict
- [pending] RTLForge R3 preference   (only if Fork A also fails to beat 0.381)
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = training; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b (Qwen/Qwen2.5-Coder-7B-Instruct), float16 on T4.
- Verifier is the hard oracle. Ladder: compiles<simulates<tests_passed (gated); synthesizes is a PARALLEL
  yosys(-sv, design-only) signal; latches = penalty. Hermetic: docker rtlforge-verifier:r0, --network none.
- R2f corpus is PROGRAM-GENERATED, NOT model-sampled (the 91 both_fail are a shared base ceiling).
- R2f STOP RULE is PRE-REGISTERED and frozen in git (sft/eval/r2f_verdict.py): PASS = W1 public pass@1 > 0.381
  strictly AND W2 gain localizes to the frozen both_fail-sequential target (majority of net public gain)
  AND W3 held-out drop <= 1 AND W4 non-seq regression <= 2. Anything else = confirmed NEGATIVE result.
- R2f decode config = R1c's exactly (greedy, gen_max_new_tokens=1024); grade_r2f fails loudly on any drift.

## Open risks
- The 91 both_fail (61 sequential) are a SHARED ceiling — base itself can't do them, so Fork A must ADD
  genuine capability; success is not assured until R2f-3 grades. W2 is the discriminator for the unfixable
  $0 corpus-size confound (771>501 => more optimizer steps; no matched-size control run).
- Template memorization: the probe (30 in-distribution templated items, never trained) may jump while the
  real untemplated eval does not — r2f_verdict emits that delta as a first-class, reportable diagnostic.
- R2f-3 needs a HUMAN Kaggle GPU retrain (host has no GPU); train_r2f.jsonl + r2f_probe.jsonl are built and
  committed; sft/kaggle/R2F_RUN.md is the operator checklist.

## NEXT ACTION
R2f-3 — human runs the Kaggle 2-epoch retrain on train_r2f.jsonl per sft/kaggle/R2F_RUN.md (kernel_r2f.py;
hyperparams byte-identical to R2e, only the data file changed). Capture the stdout loss curve between the
=== TRAIN_LOG_BEGIN/END === sentinels; pull preds.jsonl (held+public+probe). Then OFFLINE in
rtlforge-verifier:r0: python -m sft.eval.grade_r2f --preds preds.jsonl --out grade_r2f.json, then
python -m sft.eval.r2f_verdict --baseline <R1 grade> --r2f grade_r2f.json. The verdict is frozen; do NOT
retune it. R2f-2 outputs are byte-exact idempotent and the offline gate (scripts/unit_gate.sh) runs
test_r2f_mix + test_r2f_verdict in-container.

## HUMAN ACTION
HUMAN ACTION: R2f-3 Kaggle GPU retrain. Everything host-side (merged corpus, probe, kernel, grading harness,
frozen verdict, frozen target set) is committed. Follow sft/kaggle/R2F_RUN.md steps 1-6; paste the loss-curve
stdout block and drop preds.jsonl at sft/runs/r2f/preds.jsonl for offline grading.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
