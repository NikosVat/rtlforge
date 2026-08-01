# STATE — grounded-hw-llm   (paste THIS file to resume the planning chat)
SYSTEM: repo self-maintains via CLAUDE.md — it reads this, does the work, then rewrites it +
appends docs/RESULTS.md + docs/DECISIONS.md and commits. Guard: scripts/check_state.py.
Updated: 2026-08-01
Phase: RTLForge R3-2d baseline job — HUMAN Kaggle run of kernel_r3_baseline (dtype-matched base, EVAL ONLY); R3-2a/2c machinery + load-config guard + verdict amendment + R3-2e/2f pre-launch guards DONE. NOTHING LEFT ON THE MACHINE SIDE — the next artifact must come from the human Kaggle run.
Last unit: R3-2h — the bootstrap now resolves the SAME nested mount `_preflight` does
(`/kaggle/input/datasets/<owner>/<slug>`), by CONTENT (payload_manifest.json), not the shallow glob
that reported matches=[]. (R3-2g: a push that reports success MUST have uploaded the staged file.)

## Gates
- [DONE] Phase 0 setup
- [DONE] RTLForge R0 verifier
- [DONE] RTLForge R1 baseline   (qwen2.5-coder-7b; public pass@1=0.381, held pass@1=1.000 — FLOAT16)
- [DONE] RTLForge R2 SFT data   (R2a-R2d: 501 verifier-graded, overlap-guarded examples)
- [DONE] RTLForge R2 SFT run (R2e) — CONCLUDED INERT (3ep 0.368, 2ep 0.355 < base 0.381)
- [DONE] RTLForge R2 SFT (Fork A / R2f) — CLOSED NEGATIVE (R2-CLOSE): pre-reg W4 FAIL; +3 net public = noise (p=0.68); memorization confirmed. CROSS-DTYPE; within-dtype recompute UNRUN. Stands.
- [DONE] RTLForge R3-1 preference MACHINERY — pool, build_pairs, FROZEN stop rule (r3_verdict UNRUN), sampling kernel kernel_r3, abstention probe. NO training.
- [DONE] RTLForge R3-2a/2c ingest + fail-cheap — validate_candidates, parse_baseloss, wrong-kernel sentinel, budget probe + 9.0h ABORT (D37), SHARD=i/N + merge_candidates, fixture quarantine.
- [DONE] RTLForge R3-2d load-config confound RESOLVED (mechanism) — load_config recorded+asserted (kernel_r3 sidecar; grade_r2f.assert_load_parity); referent amended to a MEASURED same-load baseline before any R3 number (D39); seed by code (D40); kernel_r3_baseline.py + r2f_recompare.py UNRUN.
- [DONE] RTLForge R3-2e pre-launch guards — seed semantics CASE A verified at the call site (D41); a test drives the REAL writer (bytes + field set); fixture roster fails MISSING/UNDECLARED (D42).
- [DONE] RTLForge R3-2f kernels LOADABLE on Kaggle (R3-2d SMOKE died at import, no module 'sft') — payload ships sft/kaggle/* (D43); push stages+pins (D44); identity prints first; SMOKE output quarantined; test_kernel_importable reproduces the crash. D45 (payload ships its own verifier) DEFERRED post-baseline; R3-2g did not touch that path.
- [DONE] RTLForge R3-2g PUSH-OR-FAIL — `PUSH=1` could exit 0 having uploaded NOTHING (creds check
  gated the push; Kaggle then ran the stale R2f-era kernel). Creds gate REMOVED; a push is "done" only after byte-identical readback (D46); metadata DERIVED per push from the staged kernel's unit (D47); raw push path closed by a sentinel code_file (D48); test_push_guard asserts push CALLS.
- [DONE] RTLForge R3-2h BOOTSTRAP MOUNT SHAPE — the payload mounts NESTED at
  `/kaggle/input/datasets/<owner>/<slug>`, not shallow `/kaggle/input/<slug>`; the shallow-only glob
  reported matches=[] (machine-side "done" but the kernel could not start). _bootstrap_payload now
  globs BOTH shapes, validates by CONTENT (payload_manifest.json directly under the root),
  realpath-dedups (nested wins), prints `[bootstrap] payload root=`, fails NAMED on 0/>1 (D50);
  test_bootstrap_resolution drives the real bootstrap of every entrypoint over both shapes.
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
- LOAD CONFIG IS A MEASURED VARIABLE, NOT AN ASSUMPTION (D38/D39): R1c's 0.381/1.000 were float16 UNQUANTIZED, R3 runs 4-bit NF4; every artifact records load_config, parity is ASSERTED, and comparing pass@1 across load configs is refused, non-zero.
- R3 INITIALIZES FROM BASE, NOT the R2f adapter. Decode SEPARATION: candidate gen SAMPLED (k=8, temp0.8, top_p0.95, seed 20260729, per-cand seed = SAMPLING_SEED+candidate_idx, POSITION-INDEPENDENT — D40); EVAL decode stays R1c greedy (do_sample=false, 1024).
  That row `seed` is honored BY CODE: one generate() per candidate (batch=1); batching k into one call is GATED (D41).
- R3 pair composite LOCKED D33; <=35% templated_seq PAIR cap D35; abstention separate D34; R3-2a diagnostics FROZEN non-gating D36; runtime budget PRE-REG D37 (9.0h / probe 16).
- Kaggle kernels import sft.kaggle.* from the PAYLOAD (17 files) via a path-only bootstrap (D43/D44).
- sft/kaggle/.push/ IS THE ONLY SUPPORTED PUSH PATH (D46/D47/D48). `PUSH=1` means PUSH OR FAIL: no exit 0 unless the pushed kernel was READ BACK and cmp'd byte-identical to the staged file.
  Kernel choice is `KERNEL=` (default kernel_r3_baseline.py); sft/kaggle/kernel-metadata.json is a SENTINEL (code_file `__USE_build_and_push.sh__`, absent by design) — never edit it, never push by hand.
- R3 STOP RULE PRE-REGISTERED + FROZEN (r3_verdict.py, UNRUN). THRESHOLDS UNCHANGED: P1 McNemar p<0.05, P2 breaks<=2, P3 held drop<=1, P4 delta>=+0.20 flags only.
  Only the REFERENT moved (D39): the measured same-load-config baseline, read from the artifact, not the literal 0.381.
- Host tests via `uv run --frozen pytest`; grading + build_pairs on REAL artifacts run INSIDE rtlforge-verifier:r0 (--network none) because yosys is container-only.

## Open risks
- The dtype-matched baseline is NOT yet measured — the referent is defined, its VALUE is TBD. Leg B (float16 public) separates quantization from library drift since R1c; if leg B also moves, say both.
- Pool skew: 77% of POOL is templated_seq but the <=35% cap binds on PAIRS; watch realized share.
- Memorization latent (R2f probe delta +0.267, an internal within-load contrast, unaffected by D38).
- No R3 number exists yet — verdict falsifiable but UNRUN. Machinery outputs are NOT results.
- The readback poll is bounded (5 x 6s) and FAILS on timeout by design: slow Kaggle propagation reads as a failed push. Re-run the push; never override the guard. Comparison is LF-normalized (D49): the pulled file is CRLF on Windows while the staged artifact is LF; a real content byte still fails. NOT yet confirmed against real Kaggle bytes (no CLI/creds here) — operator's next push confirms via .push/readback_debug/.

## NEXT ACTION
Nothing left machine-side (R3-2c/2d/2e/2f/2g/2h green; the import crash is fixed + regression-tested,
the bootstrap now resolves the nested mount, and a push that uploads nothing can no longer report
success). Run JOB 0 exactly as sft/kaggle/R3_RUN.md specifies — push ONLY via
`SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh` (KERNEL defaults to kernel_r3_baseline.py; do NOT
edit kernel-metadata.json, do NOT push by hand). It ends in `[push] readback OK: Kaggle holds <sha>`
or exits non-zero — exit 0 without that line means STOP. Then confirm the run page's line 1 is
`[kernel] unit=R3-2d script=kernel_r3_baseline.py` and line 2 is `[bootstrap] payload root=`
`/kaggle/input/datasets/<owner>/rtlforge-sft-r2e`; SMOKE then full on T4x2, FOUR stdout lines in
order, ABORT otherwise. Grade r3_baseline_preds.jsonl offline -> the baseline referent; THEN
kernel_r3 (`KERNEL=kernel_r3.py`).

HUMAN ACTION: run the R3-2d baseline Kaggle job.

(Status vocab: DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS/NEXT; Phase names it.)
