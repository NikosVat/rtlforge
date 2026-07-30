# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-07-30
Phase: RTLForge R3 preference — init from BASE; R2 (Fork A) CLOSED NEGATIVE, documented (R2-CLOSE done)

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [DONE] RTLForge R2 SFT run (R2e) — CONCLUDED INERT (3ep 0.368, 2ep 0.355 < base 0.381)
- [DONE] RTLForge R2 decision fork (R2e-8) — operator picked A (programmatic sequential-corpus SFT)
- [DONE] RTLForge R2f-1/1b/2/2b — seqgen pool, corpus mix (771), FROZEN grade+verdict, manifest payload
- [DONE] RTLForge R2f-3 graded — VERDICT FROZEN: FAIL (W4 nonseq_regression 3>2); pass=false
- [DONE] RTLForge R2 SFT (Fork A) — CLOSED NEGATIVE (R2-CLOSE): pre-registered W4 FAIL stands; exploratory
  stats show +3 net public = noise (McNemar p=0.68), real effect is redistribution (+10 shared-ceiling
  fixes paid by -10 elsewhere), template memorization confirmed (probe 0.667 vs public 0.400). Adapter
  retrieved + archived (sha256 7f89b7bd..., weights .gitignored). Same treatment as R2e.
- [NEXT] RTLForge R3 preference — initialize from BASE (Qwen/Qwen2.5-Coder-7B-Instruct), NOT the R2f adapter
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = training; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b, float16 on T4. Verifier is the hard oracle (hermetic R0).
- R2f STOP RULE (r2f_verdict.py, frozen in git): PASS = W1 pub>0.381 AND W2 localizes AND W3 held-drop<=1
  AND W4 non-seq regression<=2. R2f-3 = FAIL on W4 => R2 closes NEGATIVE (conjunctive; W1-pass alone is
  NOT license to proceed — the loose "only if it fails to beat 0.381" paraphrase is superseded).
- R3 preference INITIALIZES from BASE, NOT the R2f adapter (a failed arm must not re-enter the pipeline;
  its forgetting would propagate; an SFT-init gain would be unattributable at $0). SFT-init R3 = future
  work, not run. Decode stays R1c exactly (greedy, 1024).
- Host tests run via `uv run --frozen pytest`; pydantic-settings pinned in the dev group.

## Open risks
- Corpus-size confound is a STANDING limitation for the paper: 501 -> 771 at fixed 2 epochs = more
  optimizer steps, and no $0 matched-size non-sequential control run exists. W2 localization is the
  discriminator (a diffuse step-count effect would not concentrate on both_fail-91).
- Template memorization CONFIRMED as diagnostic (not capability): probe pass@1 0.667 vs public 0.400
  (delta +0.267), driven by low-entropy families (counters 5/5, shift 4/4, edge 6/7; fsm only 5/14).
- PROVENANCE GAP (i): the R2e 2-epoch loss trajectory is unrecoverable (Kaggle stdout only) — no
  R2e-vs-R2f side-by-side loss curve. R2f train_log.jsonl IS now on disk (loss 0.137->0.021, 90 steps).

## NEXT ACTION
R3 preference (planning chat to scope). Initialize from BASE Qwen/Qwen2.5-Coder-7B-Instruct — the R2f
adapter is RETAINED as a negative-result artifact but is NOT an input to R3. Design the preference
signal (verifier-graded pairs) and the $0 dual-T4 run; keep decode = R1c (greedy, 1024) and the
hermetic R0 verifier as the oracle. No R2g; do not propose one.

CHEAP PIGGYBACK (gap ii, $0, next Kaggle session — forward passes only, NO training, no extra session
cost): measure base-model per-corpus token-level loss on the 40-item split (originals vs sequential).
It would confirm the low-entropy-corpus claim directly (base loss already low on the templated
sequential answers) and is still unmeasured. Fold into whatever R3 session runs next.

## HUMAN ACTION
None pending. (The R2f LoRA adapter was retrieved from Kaggle and archived at
sft/runs/r2f_7b/r2f_adapter/; sha256 + byte size recorded in docs/RESULTS.md 2026-07-30.)

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
