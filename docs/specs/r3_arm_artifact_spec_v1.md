# R3 ARM ARTIFACT CONTRACT v1 — PRE-REGISTERED (R3-2t step 3)

**Status: PRE-REGISTRATION.** Committed BEFORE any generation or ingest code exists and before any
arm row exists, under the same ordering control D63 used for the copy-check spec. A contract
written after the data is not a contract.

Every path below is resolved from an existing single source; none is invented here. Where a name
does not yet exist as a constant it is marked **NEW CONSTANT** and must be added to
`sft/r3_config.py` (the single committed source, D56/R3-2q-a) — never re-declared in two places.

---

## 1. Artifact paths

| what | path | resolved from |
|---|---|---|
| arm rows | `sft/data/r3_arm_preds.jsonl` | the `sft/data/r3_arm*.jsonl` guard glob in `tests/test_r3_p1_protocol.py:154`; sibling of `r3_screen_preds.jsonl` / `r3_baseline_preds.jsonl` |
| arm env block | `sft/runs/r3_baseline/arm_env.json` | sibling of `sft/runs/r3_baseline/screen_env.json` (`r3_screen_audit.SCREEN_ENV`) |
| arm pip freeze | `sft/runs/r3_baseline/arm_pip_freeze.txt` | the session's `/kaggle/working/pip_freeze.txt` (`kernel_r2f._dump_pip_freeze`, `kernel_r2f.py:187-189`) |
| arm mode banner | `sft/runs/r3_baseline/arm_banner.txt` | the `MODE_BANNER` line (`kernel_r3_baseline.py:74-75`) |
| arm grade | `sft/runs/r3_baseline/grade_arm_4bit.json` | `r3_p1_protocol.R3_ARM_OUTPUTS` (`r3_p1_protocol.py:68`) |
| P1–P4 verdict | `sft/runs/r3/r3_p1p4.json` | `sft/runs/r3/` is the arm verdict dir named by `r3_p1_protocol.R3_ARM_OUTPUTS` (`r3_p1_protocol.py:69`) |

Note: every path under `sft/runs/r3/` and every `sft/data/r3_arm*.jsonl` trips
`r3_p1_protocol.assert_no_r3_number()`. That is CORRECT and intended — the D59 amendment is
pre-registration only while no R3 number exists, and it becomes VOID (loudly) the moment one does.
Until the real run lands, all fixtures live in `tmp_path`, never at these paths.

## 2. Exact row schema

One JSON object per line, UTF-8, `\n`-terminated. Exactly these eight keys, no others:

| key | type | value |
|---|---|---|
| `id` | str | the task id |
| `split` | str | `held` \| `public` \| `probe` |
| `completion` | str | raw generated text, unextracted |
| `leg` | str | `R3_ARM_4bit_nf4` — **NEW CONSTANT** `R3_ARM_LEG`, parallel to `LEG_A = "A_4bit_nf4"` (`r3_p1_protocol.py:61`) |
| `load_config` | obj | the config DERIVED from the loaded model (`kernel_r3.derive_load_config`), never the requested dict |
| `run_id` | str | uuid4, **the same value on every row of the run** |
| `run_started_utc` | str | ISO-8601 UTC, `YYYY-MM-DDTHH:MM:SSZ` |
| `kernel_script` | str | the emitting script's filename |

The last three are `r3_screen_audit.RUN_FIELDS` (`r3_screen_audit.py:81`) — the per-RUN stamp.
**run_id is stamped on EVERY row.** Content fields are identical by design when the path is
deterministic, so only a per-run field can tell a second execution from a copy.

The de-stamped key set (`{completion, id, leg, load_config, split}`) equals Leg A's key set exactly,
as verified on disk. Any other key is KEYSET_DRIFT.

## 3. Per-run env json — the SAME 11 measured keys as `screen_env.json`

Enumerated literally by reading `sft/runs/r3_baseline/screen_env.json`:

1. `torch` 2. `transformers` 3. `accelerate` 4. `bitsandbytes` 5. `tokenizers` 6. `cuda`
7. `model_revision` 8. `kaggle_kernel_slug` 9. `run_started_utc` 10. `screen_n` 11. `kernel_script`

Plus the 12th tying key `run_id`, exactly as `screen_env.json` carries it, so the block names the
rows it describes.

The key NAME `screen_n` is kept unchanged (it holds the arm's row count, 197). Renaming it would
fork the 11-key resolution rule in `kernel_r3_baseline._screen_env` (`kernel_r3_baseline.py:220-249`)
and `r3_screen_audit.provenance_check` into two, which is precisely the duplication D56 forbids.

Resolution is HARD-FAIL: any key resolving to `None` or `""` aborts the run rather than emitting a
partial block. Reconstructing a value from another run, the host, or the lockfile is INFERENCE, not
measurement, and must never be written as if measured.

Also captured, both channels (stdout AND file), because the log is what survives when the operator
forgets to copy back and the file is what they ship:

- the **mode banner** line — `[mode] SCREEN_N=… path=… kernel_script=… run_id=…`
- that session's **pip freeze** — `_dump_pip_freeze()` writes `/kaggle/working/pip_freeze.txt`.
  The R3-2p screen session wrote it and it was NEVER COPIED BACK
  (`sft/runs/r3_baseline/screen_skiplist.json`, statement 7), so the repo holds no copy. For the arm
  the copy-back is part of THIS contract, not an operator courtesy.

## 4. Ingest is HARD-FAIL / NO-REPAIR (D60)

A missing stamp, or any key mismatch, yields `SCHEMA_INSUFFICIENT`: the ingest REFUSES.

- no partial grade — nothing is graded, not even the conforming rows
- no repair — no field is filled in, defaulted, back-derived or transcribed
- no laundering — the only remedy is a RERUN under a conforming kernel

An artifact that cannot answer the question is not a weaker answer; it is no answer.

## 5. Id set AND order equal Leg A's 197-row input exactly

`set == True` **and** `order == True`. Verified against `sft/data/r3_baseline_preds.jsonl`
(leg `A_4bit_nf4`, 197 rows), whose emission order is:

```
held  12  ->  public 155  ->  probe  30        (197)
```

which is `LEG_A_SPLITS` order (`sft/r3_config.py:41-42`): `held_out.jsonl`, `public.jsonl`,
`r2f_probe.jsonl`. Splits: **155 public / 12 held / 30 probe.**

An id-set match with a different order is a FAIL, not a warning: the audit's subset check already
treats emission order as evidence (`r3_screen_audit.subset_check`), and a reordered artifact is not
the run the contract describes.

## 6. Protocol — (a) SINGLE-RUN-VALID, read only through the boundary

ONE run per config. A per-task pass is that run's verdict. P1 is McNemar exact two-sided over the
discordant pairs.

The protocol is read **ONLY** through `r3_screen_audit.require_certified_selection()`
(`r3_screen_audit.py:328`). `protocol_selected.json` is **never opened directly** by any consumer —
that function is the sole sanctioned reader, and it hard-fails unless `screen_audit.json` reads
`INDEPENDENT_PROVENANCED`. Pinned by a test, not by convention.

## 7. Decode and load — both frozen, both from the single source

- **decode**: the frozen R1c greedy config — `do_sample=False`, `max_new_tokens=1024`
  (`R3_EVAL_DECODE` + `GEN_MAX_NEW_TOKENS`, `sft/r3_config.py:21-22`). Seed **by code** (D40); there
  is no sampling seed to set because the decode is greedy.
- **load**: `R3_ARM_LOAD_CONFIG` (`sft/r3_config.py:29-37`) — 4-bit NF4, `double_quant=False` (D56).
  Re-asserted from the MODEL's own report after loading via
  `kernel_r3.assert_arm_load_config` (`kernel_r3.py:248`), so a kwarg rename cannot silently
  re-open the D39 confound.

This is the EVAL decode, not `R3_SAMPLING_DECODE`. The two stay apart on purpose.

## 8. INHERITED CAVEAT — independence is not claimed from in-file stamps alone

Carried forward in force from the R3-2s finding, and it applies to the arm exactly as it applied to
the screen:

> A `cp` of an existing artifact with stamps bolted on afterwards is byte-for-byte what a
> deterministic rerun produces. **No in-file rule separates them**, and any rule that did would make
> a deterministic verdict unreachable for every artifact.

Therefore **independence will NOT be claimed from the in-file stamps alone.** The basis of the claim
is evidence produced OUTSIDE the rows, and all three legs must be present:

1. the **mode banner** `run_id` on the run page, matching the rows;
2. the **11 measured env keys**, resolved by the run, not reconstructed;
3. that session's **pip freeze**.

If any leg is absent the arm is PROVISIONAL (D61), not independent. Do not overstate this in the
paper.
