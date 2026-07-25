# Task-set provenance

## public.jsonl — vendored from VerilogEval
- **Upstream repo:** https://github.com/NVlabs/verilog-eval
- **Pinned commit:** `c498220d0a52248f8e3fdffe279075215bde2da6`
- **Subset used:** `dataset_spec-to-rtl/` (spec → RTL problems, 156 upstream →
  **155 normalized**).
- **Exclusions (1):** `Prob099_m2014_q6c` — upstream is internally inconsistent
  at this commit: its `_ref.sv` declares outputs `Y1`/`Y3` while `_test.sv` wires
  `Y2`/`Y4` (and the prompt text is garbled), so the golden reference does not
  compile against its own testbench. Excluded in `eval/normalize.py::EXCLUSIONS`
  rather than fabricating a reference. All other 155 references pass.
- **License:** MIT © 2023–2024 NVIDIA Research Projects. The upstream license
  is preserved verbatim in `eval/tasks/UPSTREAM_LICENSE`.
- **Fetch:** `bash eval/fetch_verilogeval.sh` clones the repo at the pinned SHA
  into `data/verilog-eval/` (git-ignored). `python -m eval.normalize` then
  regenerates `public.jsonl`. Only the normalized JSONL is committed, so all
  grading runs offline under `--network none`.

### Normalization adapter
Upstream names the candidate `TopModule` and the golden `RefModule`, and the
testbench reports `Mismatches: N in M samples`. Our R0 verifier takes only
`(design, testbench)` and keys off `RTLFORGE_PASS`/`RTLFORGE_FAIL`. So per problem:
- `reference` = upstream `_ref.sv` with `RefModule` → `TopModule` (a valid candidate).
- `testbench` = upstream `_ref.sv` (RefModule oracle) + `_test.sv`, with a
  sentinel injected after the `Mismatches:` print: 0 mismatches → `RTLFORGE_PASS`.
- `dut_top` = `TopModule`.

## held_out.jsonl — original, hand-authored
- **Source:** `eval/held_out_src.py` (single source of truth; `normalize.py`
  regenerates both `held_out.jsonl` and `held_out_refs/<id>.v`).
- 12 original spec-to-RTL problems (easy + medium, combinational + simple
  sequential). Not copied or paraphrased from VerilogEval — enforced by
  `tests/eval/test_contamination.py` (8-gram overlap < 0.15).
- Each problem's testbench is directed/exhaustive and prints the R0 sentinels.
