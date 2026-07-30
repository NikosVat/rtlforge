# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-30
Phase: RTLForge R2 SFT (Fork A) — R2f-3 graded: verdict FAIL (W4 forgetting); R2f-3b operator decision NEXT

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [DONE] RTLForge R2 SFT run (R2e) — CONCLUDED INERT (3ep 0.368, 2ep 0.355 < base 0.381)
- [DONE] RTLForge R2 decision fork (R2e-8) — operator picked A (programmatic sequential-corpus SFT)
- [DONE] RTLForge R2f-1/1b/2/2b — seqgen pool, corpus mix (771), FROZEN grade+verdict, manifest payload
- [DONE] RTLForge R2f-3 graded — VERDICT: FAIL (W1 pass 0.400>0.381, W2 localized, W3 held-drop 1,
  W4 non-seq regression 3>2 => confirmed NEGATIVE); masking sound, grade reproducible, adapter NOT retrieved
- [NEXT] RTLForge R2 fork-A resolution (R2f-3b) — operator picks R3 preference or close R2 negative (W1 beat bar, stop rule FAILED)
- [pending] RTLForge R3 preference
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = training; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b, float16 on T4. Verifier is the hard oracle (hermetic R0).
- R2f corpus PROGRAM-GENERATED (91 both_fail = shared base ceiling; 61 sequential = W2 target).
- R2f STOP RULE frozen in git (r2f_verdict.py): PASS = W1 pub>0.381 AND W2 localizes AND W3 held-drop<=1
  AND W4 non-seq regression<=2. R2f-3 result = FAIL on W4. Decode = R1c exactly (greedy, 1024).
- Host tests run via `uv run --frozen pytest`; pydantic-settings now pinned in the dev group too.

## Open risks
- R2f-3b is a real fork: W1 (0.400>0.381) beat the bar and W2 localized to the sequential target
  (net_target_gain 7 of net_public_gain 3), but W4 catastrophic forgetting (3 non-seq regressions) FAILS
  the pre-registered rule. The R3 trigger ("only if Fork A fails to beat 0.381") is not cleanly met.
- Template memorization CONFIRMED as diagnostic: probe pass@1 0.667 vs public 0.400 (delta +0.267) — the
  in-distribution templated probe jumped far more than the real eval. Do NOT read probe as capability.
- ADAPTER LOST-RISK: r2f_adapter is only in the ephemeral Kaggle session (/kaggle/working); not on disk.
  R3 preference needs this checkpoint; if the session is gone the run may be unreproducible.

## NEXT ACTION
R2f-3b — OPERATOR decision (planning chat), do NOT auto-start R3. R2f-3 is graded and frozen: FAIL by the
pre-registered stop rule (W4), yet W1 beat 0.381 and W2 localized. Decide: (a) proceed to R3 preference using
the R2f adapter as the SFT init, or (b) close R2 as a confirmed negative and write it up. Either way the
adapter MUST be retrieved first (see HUMAN ACTION) or R3/repro is blocked. Provenance for the paper is bound
in docs/RESULTS.md 2026-07-30 (payload sha256 7498eefa3e43, grade/verdict JSON hashes).

## HUMAN ACTION
HUMAN ACTION (time-sensitive): retrieve the R2f LoRA adapter from Kaggle before the session expires. It is
NOT on local disk — only at /kaggle/working/r2f_adapter in the R2f run. Steps: open the committed Kaggle
kernel run > Output/Data tab > download the r2f_adapter dir (adapter_config.json + adapter_model.safetensors
+ tokenizer files) > drop at sft/runs/r2f_7b/adapter/. Then record its sha256 + byte size in RESULTS. If the
session is already gone, report the run as unreproducible (a FLAG), do not pretend otherwise.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
