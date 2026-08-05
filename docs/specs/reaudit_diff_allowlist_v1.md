# Re-audit diff allowlist v1 — R3-2t step 1c

**Status: PRE-REGISTERED.** Written and committed BEFORE the second `--audit` invocation is run.
Derived by reading the report-writing code only. Deriving an allowlist from an observed diff is
forbidden: it would license whatever happened to move.

Scope: the fields of `sft/runs/r3_baseline/screen_audit.json` that a second
`python sft/eval/r3_screen_audit.py --audit` may legitimately change, given that no other artifact
on disk has changed between the two invocations.

**The allowlist has exactly one member: `note`.**

## Derivation — every top-level key of the written report

The file written is `_render(audit())` = `json.dumps(rep, indent=2, sort_keys=True)`
(`sft/eval/r3_screen_audit.py:349`), written with `newline="\n"`
(`sft/eval/r3_screen_audit.py:403`), so key order and line endings are fixed by code, not by the
platform. `rep` is constructed at `sft/eval/r3_screen_audit.py:312-324`; those eleven keys are the
whole file.

| key | source | file:line | may change? |
|---|---|---|---|
| `unit` | string literal `"R3-2s"` | `r3_screen_audit.py:312` | no — constant |
| `copy_check_spec` | module constant `COPY_CHECK_SPEC` | `r3_screen_audit.py:74`, emitted `:312` | no — constant |
| `overall` | derived from `failing` | `r3_screen_audit.py:297-306` | no — pure function of the four checks |
| `determinism_verdict` | derived from `overall` + `copy["completion_identical"]` | `r3_screen_audit.py:309-311` | no — same |
| `failing_checks` | derived from the four checks | `r3_screen_audit.py:297-305` | no — same |
| `a_copy_check` | `copy_check()` | `r3_screen_audit.py:98-198` | no — pure function of `r3_screen_preds.jsonl`, `r3_baseline_preds.jsonl`, `screen_env.json` |
| `b_subset_check` | `subset_check()` | `r3_screen_audit.py:222-232` | no — pure function of `r3_screen_preds.jsonl` + the public split file |
| `c_grade_check` | `grade_check()` | `r3_screen_audit.py:243-256` | no — pure function of `grade_screen_4bit.json`, `grade_base_4bit.json` |
| `d_provenance` | `provenance_check()` | `r3_screen_audit.py:260-283` | no — pure function of `screen_env.json` |
| `selection_status` | one of two string literals, selected by `overall` | `r3_screen_audit.py:316-321` | no — constant per branch, and the branch is pinned by `overall` |
| **`note`** | **string literal, edited by step 1d** | **`r3_screen_audit.py:322-324`** | **YES — the only member of this allowlist** |

## There is no timestamp, duration or absolute-path field

Claimed exhaustively, from the code:

- The module's entire import list is `argparse, json, sys, pathlib.Path`
  (`r3_screen_audit.py:36-39`). No `time`, `datetime`, `uuid`, `random`, or `os`. Nothing in the
  report can be clock- or entropy-derived.
- The only uses of the filesystem root are `ROOT = Path(__file__).resolve()...`
  (`r3_screen_audit.py:41`) and `sys.path.insert(0, str(ROOT))` (`r3_screen_audit.py:42`). Neither
  value is ever placed in the report.
- Every path that DOES reach the report is a basename, never an absolute path:
  `"path": env_path.name` (`r3_screen_audit.py:264`, `:282`) and `env_path.name` inside the
  `STAMP_ENV_MISMATCH` explanation (`r3_screen_audit.py:164`).
- The timestamps that appear in the report — `run_started_utc` inside
  `d_provenance.recorded` (`r3_screen_audit.py:283`) and inside the screen rows read by
  `copy_check` — are READ from `screen_env.json` and `r3_screen_preds.jsonl`. They are recordings
  of the Kaggle run, not values produced at audit time, and `--audit` does not write either file.

## Side effect that is not part of this file

`_audit_cli` also calls `stamp_selection` (`r3_screen_audit.py:404`), which writes
`protocol_selected.json`. It is not part of `screen_audit.json`, and it is already a no-op here:
the file carries `copy_check_spec == "v2"` since the R3-2s release, so it returns `False` without
writing (`r3_screen_audit.py:389-390`).

## Enforcement

`sft/runs/r3_baseline/screen_audit.as_released.json` holds the released bytes. Step 1e diffs the
re-audit output against it; anything outside this allowlist is a HARD FAIL — the re-audit output is
NOT installed, the released bytes stay in place, and the unit stops. The same allowlist is pinned in
`tests/test_screen_audit_as_released.py::test_live_report_differs_from_as_released_only_inside_the_allowlist`.
