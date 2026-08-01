#!/usr/bin/env bash
# R3-2a decisive gate: HARNESS SOUNDNESS ONLY — the preference-pair machinery, the frozen R3
# stop rule, the sampling/eval decode separation, the R3 payload packaging, and the NEW
# candidate-ingest validator + BASELOSS parser all behave, run offline in the hermetic R0
# verifier image (--network none). It asserts NO scientific outcome (no R3 number exists yet —
# R3 candidate generation is a future human-run Kaggle job). What it proves:
#   test_r3_pairs.py              composite score + pairing rules + <=35% templated_seq cap +
#                                 no-signal drop + idempotent rebuild + hermetic-verify wiring +
#                                 the STEP-2 structural() ingest guard on --candidates
#   test_r3_verdict.py            the PRE-REGISTERED P1-P4 stop rule behaves as frozen
#   test_r3_decode_separation.py  candidate SAMPLING is a distinct named config; the eval decode
#                                 stays byte-identical to R1c and never reads the sampling config
#   test_r3_payload.py            the R3 pool rides the shared hash-pinned manifest (reused, not
#                                 forked); preflight accepts a good payload and fails a byte-flip
#   test_validate_candidates.py   structural + strict validator: golden passes, every hard-fail
#                                 class (schema/param/coverage/dup/non-UTF-8) exits non-zero with a
#                                 precise message; report is byte-identically idempotent
#   test_parse_baseloss.py        the BASELOSS stdout parser requires the matched sentinel pair +
#                                 kernel keys; truncated/missing-key pastes fail non-zero; a
#                                 wrong-kernel (R2f training) log is rejected before sentinel parse
#   test_kernel_identity.py       the two kernels carry distinct non-empty unit tags; kernel_r3's
#                                 is exactly R3-2 and printed before preflight (wrong-kernel guard)
#   test_r3_seed_determinism.py   the per-candidate seed is POSITION-INDEPENDENT (pure fn of
#                                 candidate_idx) so sharding/resume cannot change a candidate's seed
#   test_kernel_importable.py     every sft/kaggle entrypoint LOADS where the repo does not exist:
#                                 no module-level sft import before the bootstrap (AST), and running
#                                 the file with the repo unimportable fails with a NAMED bootstrap/
#                                 preflight error, never `No module named 'sft'` (the R3-2d crash)
#   test_bootstrap_resolution.py  the bootstrap resolves the SAME shape _preflight does: nested
#                                 datasets/<owner>/<slug> AND shallow <slug>, valid only with
#                                 payload_manifest.json directly under it; 0 or >1 distinct roots
#                                 fail NAMED (R3-2h — the shallow-only glob reported matches=[])
#   test_r3_generation_path.py    the REAL writer (_generate_to_file) driven against a stub model:
#                                 the same (prompt_id, candidate_idx) is byte-identical alone,
#                                 first, last and across a 2-shard split; and the writer's own
#                                 record + sidecar still match the golden fixture's field set
#   test_r3_budget.py             the throughput probe projects the full session and ABORTS
#                                 (non-zero, with the [budget] line + shard remediation) over budget
#   test_r3_shard_merge.py        a 2-shard fixture run merges byte-identically to the unsharded
#                                 run; overlapping parts hard-fail; a truncated part is caught by
#                                 --strict coverage, not silently accepted
#   test_r3_fixture_quarantine.py no file under sft/data carries a "fixture": true marker
#   test_load_parity.py           artifacts differing ONLY in load_config FAIL parity (the guard
#                                 whose absence produced the D38 cross-dtype confound)
#   test_r3_baseline.py           the R3-2d baseline kernel is eval-only (no training/adapter),
#                                 greedy R1c decode, leg A (4-bit, all 3 splits) before leg B;
#                                 the within-dtype R2f recompare refuses cross-dtype input
#   test_push_guard.py            PUSH=1 pushes or FAILS: against a stubbed kaggle CLI, missing
#                                 credentials exit non-zero with ZERO recorded push calls (the
#                                 no-op that reported success); a push is only "done" after the
#                                 pulled-back script cmp's byte-identical to the staged one; a
#                                 kernel whose identity disagrees with the derived metadata dies
#                                 before any push; the raw sft/kaggle push path hits the sentinel
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w'.
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "${WD}:/w" -w /w \
    rtlforge-verifier:r0 \
    pytest -q tests/test_r3_pairs.py tests/test_r3_verdict.py \
              tests/test_r3_decode_separation.py tests/test_r3_payload.py \
              tests/test_validate_candidates.py tests/test_parse_baseloss.py \
              tests/test_kernel_identity.py tests/test_r3_seed_determinism.py \
              tests/test_r3_budget.py tests/test_r3_shard_merge.py \
              tests/test_r3_fixture_quarantine.py tests/test_load_parity.py \
              tests/test_r3_baseline.py tests/test_r3_generation_path.py \
              tests/test_kernel_importable.py tests/test_push_guard.py \
              tests/test_bootstrap_resolution.py tests/test_check_state_artifacts.py
