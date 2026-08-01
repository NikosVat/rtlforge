# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-08-01
Phase: RTLForge R3-2d baseline job — HUMAN Kaggle run of kernel_r3_baseline (dtype-matched base, EVAL ONLY); R3-2a/2c machinery + load-config guard + verdict amendment + R3-2e pre-launch guards + R3-2f loadability + R3-2g push-or-fail DONE. NOTHING LEFT ON THE MACHINE SIDE — the next artifact must come from the human Kaggle run.

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000 — FLOAT16)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [DONE] RTLForge R2 SFT run (R2e) — CONCLUDED INERT (3ep 0.368, 2ep 0.355 < base 0.381)
- [DONE] RTLForge R2 SFT (Fork A / R2f) — CLOSED NEGATIVE (R2-CLOSE): pre-reg W4 FAIL; +3 net public = noise (p=0.68); memorization confirmed. CROSS-DTYPE; within-dtype recompute UNRUN. Stands.
- [DONE] RTLForge R3-1 preference MACHINERY — pool, build_pairs, FROZEN stop rule (r3_verdict UNRUN), sampling kernel kernel_r3, abstention probe. NO training.
- [DONE] RTLForge R3-2a/2c ingest + fail-cheap — validate_candidates, parse_baseloss, wrong-kernel sentinel, budget probe + 9.0h ABORT (D37), SHARD=i/N + merge_candidates, fixture quarantine.
- [DONE] RTLForge R3-2d load-config confound RESOLVED (mechanism) — load_config is a first-class
  recorded+asserted field (kernel_r3 sidecar meta; grade_r2f.assert_load_parity); verdict referent
  amended to a MEASURED same-load baseline BEFORE any R3 number (D39); seed by code (D40);
  kernel_r3_baseline.py + r2f_recompare.py UNRUN.
- [DONE] RTLForge R3-2e pre-launch guards — seed semantics CASE A verified at the call site (D41); a test drives the REAL writer (bytes + field set); fixture roster fails MISSING/UNDECLARED (D42).
- [DONE] RTLForge R3-2f kernels LOADABLE on Kaggle — R3-2d SMOKE died at import (no module 'sft').
  Payload ships sft/kaggle/* (17 files) + path-only bootstrap (D43); push stages+pins (D44); identity
  prints first; SMOKE output quarantined; test_kernel_importable reproduces the crash it fixes.
- [DONE] RTLForge R3-2g PUSH-OR-FAIL — `PUSH=1` could exit 0 having uploaded NOTHING (the creds
  check gated the push; Kaggle then ran the stale R2f-era kernel). Credential gate REMOVED; a push
  is "done" only after the kernel is pulled back and cmp'd byte-identical (D46); metadata is DERIVED
  per push from the staged kernel's own unit tag (D47); the raw sft/kaggle push path is closed by a
  sentinel code_file (D48). test_push_guard.py asserts recorded push CALLS, not exit codes.
- [NEXT] RTLForge R3-2d baseline JOB — HUMAN Kaggle run of kernel_r3_baseline (R3_RUN.md JOB 0, T4x2,
  EVAL ONLY): leg A 4-bit held+public+probe (197), then leg B float16 public (155) -> preds -> grade.
- [pending] RTLForge R3-2 candidate generation — kernel_r3 sampled k=8 (runs AFTER the baseline lands)
- [pending] RTLForge R3-3 — build pairs on REAL candidates, preference-train from BASE, grade, r3_verdict
- [pending] RTLForge R4 release
- [pending] SpecGuard S0-S4
- [pending] Paper

## Locked decisions
- Monorepo. Laptop (RTX 3060, 6 GB) = dev + RTL verifier; Kaggle free dual-T4 = compute; budget $0.
- Base model LOCKED (R1c): qwen2.5-coder-7b. Verifier is the hard oracle (hermetic R0).
- LOAD CONFIG IS A MEASURED VARIABLE, NOT AN ASSUMPTION (D38/D39): R1c's 0.381/1.000 were float16
  UNQUANTIZED; R3 runs 4-bit NF4. Every generation artifact records load_config and parity is
  ASSERTED; comparing pass@1 across load configs is refused, non-zero.
- R3 INITIALIZES FROM BASE, NOT the R2f adapter. Decode SEPARATION: candidate gen SAMPLED (k=8,
  temp0.8, top_p0.95, seed 20260729, per-cand seed = SAMPLING_SEED+candidate_idx, POSITION-
  INDEPENDENT — D40); EVAL decode stays R1c greedy (do_sample=false, 1024). That row `seed` is
  honored BY CODE: one generate() per candidate (batch=1); batching k into one call is GATED (D41).
- R3 pair composite LOCKED D33; <=35% templated_seq PAIR cap D35; abstention separate D34; R3-2a diagnostics FROZEN non-gating D36; runtime budget PRE-REG D37 (9.0h / probe 16).
- Kaggle kernels import sft.kaggle.* from the PAYLOAD (17 files) via a path-only bootstrap, and are pushed ONLY by build_and_push.sh, which stages the code_file and pins the manifest sha (D43/D44).
- sft/kaggle/.push/ IS THE ONLY SUPPORTED PUSH PATH (D46/D47/D48). `PUSH=1` means PUSH OR FAIL: the
  script cannot exit 0 unless the pushed kernel was READ BACK and cmp'd byte-identical to the staged
  file. Kernel selection is `KERNEL=` (default kernel_r3_baseline.py); kernel-metadata.json in
  sft/kaggle/ is a SENTINEL (code_file `__USE_build_and_push.sh__`, absent by design) — never edit it.
- R3 STOP RULE PRE-REGISTERED + FROZEN (r3_verdict.py, UNRUN). THRESHOLDS UNCHANGED: P1 McNemar
  p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20 flags only. Only the REFERENT moved (D39):
  the bar is the measured same-load-config baseline, read from the artifact, not the literal 0.381.
- Host tests via `uv run --frozen pytest`; verifier (yosys) container-only, so grading + build_pairs
  on REAL artifacts runs INSIDE rtlforge-verifier:r0 (--network none).

## Open risks
- The dtype-matched baseline is NOT yet measured — the referent is defined, its VALUE is TBD. Leg B
  (float16 public) separates quantization from library drift since R1c; if leg B also moves, say both.
- Pool skew: 77% of POOL is templated_seq but the <=35% cap binds on PAIRS; watch realized share.
- Memorization latent (R2f probe delta +0.267, an internal within-load contrast, unaffected by D38).
- No R3 number exists yet — verdict falsifiable but UNRUN. Machinery outputs are NOT results.
- The readback poll is bounded (5 tries x 6s) and FAILS on timeout by design. A genuinely slow
  Kaggle propagation therefore reads as a failed push: re-run the push, never override the guard.
- D45 stands unchanged (payload ships its own verifier; fix deferred post-baseline). R3-2g did not
  touch the pin-comparison path.

## NEXT ACTION
Nothing left machine-side (R3-2c/2d/2e/2f/2g green; the import crash that killed the first attempt
is fixed + regression-tested, and a push that uploads nothing can no longer report success). Run
JOB 0 exactly as sft/kaggle/R3_RUN.md specifies — push ONLY via
`SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh` (KERNEL defaults to kernel_r3_baseline.py; do NOT
edit kernel-metadata.json, do NOT push by hand). The push either ends in
`[push] readback OK: Kaggle holds <sha>` or exits non-zero — if it exits 0 without that line, STOP.
Then confirm the run page's line 1 is `[kernel] unit=R3-2d script=kernel_r3_baseline.py`, SMOKE then
full on T4x2, three stdout lines in order, ABORT otherwise. Grade r3_baseline_preds.jsonl offline ->
the baseline referent; THEN kernel_r3 (`KERNEL=kernel_r3.py`), only then R3-3.

HUMAN ACTION: run the R3-2d baseline Kaggle job.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
