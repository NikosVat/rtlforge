# R3 CANDIDATE ARTIFACT CONTRACT v1 — PRE-REGISTERED (R3-2v STEP 4)

**Status: PRE-REGISTRATION (D66).** Committed BEFORE any generation code produces a row and before
any candidate exists. The same ordering control the arm contract used at `4ce8163`. A contract
written after the data is not a contract.

This contract describes a DIFFERENT artifact from `docs/specs/r3_arm_artifact_spec_v1.md`. That one
is the greedy 197-row arm; this one is the SAMPLED candidate set. They share no decode, no row
schema and no consumer. Neither supersedes the other.

---

## 0. EXPLICIT NON-CLAIM

> **This artifact is NOT evaluated by P1–P4, is NOT compared to the referent, and produces no R3
> number. It is an input to R3-3.**

That sentence is the reason this contract exists. R3-2's arm is CANDIDATE GENERATION (D70): sampled
k=8 completions over the R3-1 training pool, consumed by `sft.pref.build_pairs` to build preference
pairs. It never touches `public.jsonl` / `held_out.jsonl` / `r2f_probe.jsonl`, it is never graded
against `grade_base_4bit.json`, and no verdict is computed on it.

The P1–P4 arm is a different thing entirely (D71): the PREFERENCE-TRAINED model's frozen greedy
decode over `LEG_A_SPLITS`. It cannot exist before R3-3 trains. The P1–P4 contrast gate therefore
moves from R3-2 to R3-3.

`base@4bit` stays EXACT & FINAL — public 46/155, held 6/12, probe 8/30 — and is not re-measured.

## 1. Artifact paths

| what | path | resolved from |
|---|---|---|
| candidate rows | `sft/data/r3_cand_preds.jsonl` | sibling of `sft/data/r3_arm_preds.jsonl`; deliberately NOT `r3_candidates.jsonl`, which `r3_p1_protocol.R3_ARM_OUTPUTS` claims |
| env block | `sft/runs/r3_cand/cand_env.json` | sibling rule of `sft/runs/r3_baseline/arm_env.json` |
| mode banner | `sft/runs/r3_cand/cand_banner.txt` | the `MODE_BANNER` line the kernel prints |
| pip freeze | `sft/runs/r3_cand/cand_pip_freeze.txt` | the session's `/kaggle/working/pip_freeze.txt` (`kernel_r2f._dump_pip_freeze`) |
| selected ids | `sft/data/r3_cand_selected_ids.json` | `scripts/r3_cand_budget.py`, pinned in `r3_cand_protocol.FROZEN_SHAS` |

**The pip freeze is CONTRACTUAL. Its absence invalidates the run.** The R3-2p screen's freeze was
written on Kaggle and never copied back (`screen_skiplist.json` statement 7), so the repo holds no
copy for the screen and no claim may cite one. That is not repeated here: ingest hard-fails without
it.

## 2. Row shape — the CONTRACT BENDS TO `build_pairs`

One JSON object per line, UTF-8, `\n`-terminated. One row per `(problem_id, sample_idx)`,
`sample_idx` 0..7, **exactly 8 rows per problem**.

`build_pairs` (and `sft.pref.pool`) already exist and are R3-1 machinery. Where this contract's
preferred naming disagreed with theirs, **the contract bent**, in two places, both recorded here:

1. **`problem_id` / `sample_idx` -> `prompt_id` / `candidate_idx`.** `validate_candidates.REQUIRED`
   — the guard `build_pairs.build` calls at its first line — hard-fails on any other names. The
   concepts are identical; only the spelling moved.
2. **The seed is `SAMPLING_SEED + sample_idx`, not a per-`(problem_id, sample_idx)` derivation.**
   `validate_candidates._check_schema` requires `seed` to lie in the pre-registered SAMPLED BAND
   `[SAMPLING_SEED, SAMPLING_SEED + K)` = `[20260729, 20260737)` at the STRUCTURAL level, and
   `seed == SAMPLING_SEED + candidate_idx` exactly under `--strict`. A per-problem seed component
   leaves that band and hard-fails the entry guard. The generation is still deterministically seeded
   per `(problem_id, sample_idx)` — the RNG is re-seeded immediately before each sample — and the
   seed remains POSITION-INDEPENDENT, which is the invariant that makes sharding and resume sound
   (`kernel_r3._candidate_seed`).

Keys, a SUPERSET of `build_pairs_input_keys` (`sft/runs/r3_cand/locate.json`):

| key | type | value |
|---|---|---|
| `prompt_id` | str | the pool `task_id` |
| `candidate_idx` | int | `0..7` |
| `seed` | int | `SAMPLING_SEED + candidate_idx` |
| `completion` | str | raw generated text, unextracted |
| `source` | str | `original` \| `templated_seq`, joined from the pool. REQUIRED by `build_pairs._pairs_for_prompt` |
| `family` | str | joined from the pool |
| `run_id` | str | uuid4, **the same value on every row of the run** |
| `path` | str | `cand` |
| `decode` | obj | the echoed sampled decode (section 3) |
| `load_config` | obj | the config DERIVED from the loaded model (`kernel_r3.derive_load_config`), never the requested dict |

`load_config` parity is read SCREEN-SIDE from the ROWS (D65), never from a grade file.

## 3. Decode

`do_sample=True`, `temperature=0.8`, `top_p=0.95`, `k=8`, `max_new_tokens=1024`, seed by code (D40).

This is `kernel_r3.R3_SAMPLING_DECODE` + `GEN_MAX_NEW_TOKENS`, imported, never re-declared. It is
NOT `R3_EVAL_DECODE` (the frozen R1c greedy config) and the two stay apart on purpose.

## 4. Load

`R3_ARM_LOAD_CONFIG` (`sft/r3_config.py`) — the single source: 4-bit NF4, `double_quant=False`
(D56). Re-asserted from the MODEL's own report after loading via `kernel_r3.assert_arm_load_config`,
so a kwarg rename cannot silently re-open the D39 confound.

## 5. DETERMINISM — explicitly NOT required and NOT gated

Sampled decode is **not byte-reproducible across runs**. Re-run identity is neither required nor
checked, and no check anywhere in this contract compares two runs' completions.

Provenance is carried instead by, and only by: per-row `run_id`, the MEASURED env block, the banner,
and the pip freeze. The R3-2s caveat is inherited in force — independence is never claimed from
in-file stamps alone.

## 6. Per-run env json — the SAME 12 keys as `arm_env.json`

`torch`, `transformers`, `accelerate`, `bitsandbytes`, `tokenizers`, `cuda`, `model_revision`,
`kaggle_kernel_slug`, `run_started_utc`, `screen_n`, `kernel_script`, plus the tying `run_id`.

The key NAME `screen_n` is kept unchanged — it holds this run's row count. Renaming it would fork
`r3_screen_audit.provenance_check` into two readers, which is the duplication D56 forbids.

Resolution is HARD-FAIL: any key resolving to `None` or `""` aborts the run rather than emitting a
partial block. Reconstructing a value from another run, the host or the lockfile is INFERENCE, not
measurement.

## 7. ENGAGEMENT CHECK — pre-registered thresholds (D72)

Evidence the arm DIFFERS from base must exist before any verdict is computed on any generation
artifact. For a sampled artifact that evidence is intra-problem diversity:

- **GATE:** `>= 90%` of problems must have `>= 2` distinct completions among their 8 samples.
- **REPORTED, never gated:** the global distinct-ratio (mean distinct completions / k) and the
  per-problem distinct counts.

If the gate fails — in the limit, every problem returning 8 identical completions — ingest hard-fails
`SAMPLING_NOT_ENGAGED`. That is exactly the R3-2u failure mode, where the "arm" was a base
re-execution and nothing said so until the kernel was read by hand. **It must be impossible to grade
past it.**

## 8. Ingest is HARD-FAIL / NO-REPAIR (D60)

A missing stamp, or any check violation, yields a refusal.

- no partial ingest — nothing is accepted, not even the conforming rows
- no repair — no field is filled in, defaulted, back-derived or transcribed
- no laundering — the only remedy is a RERUN under a conforming kernel

An artifact that cannot answer the question is not a weaker answer; it is no answer.

## 9. Named checks

`scripts/r3_cand_ingest.py`, each independently tested in `tests/test_r3_cand_ingest.py`:

1. row count == `n_selected * 8`
2. `sample_idx` set == `{0..7}` per problem; `(problem_id, sample_idx)` unique
3. id set == the sha-pinned selected ids
4. intersection with the 197 eval ids == 0
5. a single `run_id` across rows; that `run_id` ties env AND banner
6. banner carries `path=cand`; banner `run_id` matches the rows
7. env carries the 12 measured keys; `load_config` parity read from the ROWS == `R3_ARM_LOAD_CONFIG`
8. pip freeze present, non-empty, `>= 100` lines
9. ENGAGEMENT per section 7 — `SAMPLING_NOT_ENGAGED` is a HARD FAIL

Ingest REPORTS the distinct-ratio and the per-problem distinct counts; it GATES only on check 9.

Check 6 deliberately requires no staging-log token. `ARM = True   # ARM_FLAG_LINE` and
`CAND = True   # CAND_FLAG_LINE` live in `build_and_push.sh`'s output, which is never copied back;
requiring one here would fail a CONFORMING artifact on a rule no contract states. `path=cand` is
already the discriminator.

## 10. FREEZE BY BYTES (D67)

`scripts/r3_cand_protocol.FROZEN_SHAS` pins this file, `scripts/r3_cand_ingest.py`,
`sft/kaggle/cand_rows.py`, `sft/kaggle/kernel_r3_cand.py` and `sft/data/r3_cand_selected_ids.json`.
`scripts/check_state.py` verifies it every unit, alongside `r3_p1_protocol.FROZEN_SHAS`.

Freeze means drift is VISIBLE, not forbidden: changing a frozen file requires re-pinning its sha in
the SAME commit plus a DECISIONS line.
