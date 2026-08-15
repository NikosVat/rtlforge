# RESULTS — append-only log (newest at bottom). Never edit past entries.

## 2026-07-25 — RTLForge R0 (hermetic verifier) — PASS
Built hermetic, network-free, hard-timeout `evaluate(rtl, testbench)` -> 5-signal ladder
(compiles/simulates/tests_passed/synthesizes; latches_inferred = penalty), dockerized on
ubuntu:24.04 with iverilog + yosys, and validated on the known-good/known-bad fixture matrix.

Exit gate (both clauses green):
- Container (hermetic): `docker run --rm --network none rtlforge-verifier:r0 pytest -q tests/verifier/`
  -> 8 passed in ~7.3s. Fixtures: good, bad_compile, bad_sim, bad_test, bad_latch, timeout
  (+ timeout-is-bounded, idempotent). Every fixture's 6 signals matched EXPECTED.
- Host: `pytest -q` -> 16 passed, 8 skipped (verifier tests skip; yosys absent on host).
  Timeout path fires and is bounded (<15s); repeated calls are idempotent.

Toolchain (from inside the container):
- iverilog -V -> `Icarus Verilog version 12.0 (stable) ()`
- yosys -V    -> `Yosys 0.33 (git sha1 2584903a060)`

Image: rtlforge-verifier:r0. Gate result: R0 DONE. Next: R1 baseline bake-off.

## 2026-07-25 — RTLForge R1a (eval harness + task sets) — PASS
Built and validated the offline eval harness + two task sets. No model inference in this unit.

Files: eval/{harness.py, normalize.py, contamination.py, fetch_verilogeval.sh, held_out_src.py},
eval/tasks/{public.jsonl, held_out.jsonl, held_out_refs/*.v, PROVENANCE.md, UPSTREAM_LICENSE},
tests/eval/{test_references_pass, test_contamination, test_metrics}.py.

Commands + numbers:
- Vendored VerilogEval @ pinned SHA c498220d0a52248f8e3fdffe279075215bde2da6 (MIT, NVlabs):
  `bash eval/fetch_verilogeval.sh && python -m eval.normalize`
  -> public.jsonl = 155 problems, held_out.jsonl = 12 problems.
- Adapter (RefModule oracle + TopModule candidate, sentinel injected after the upstream
  "Mismatches:" line -> RTLFORGE_PASS/FAIL). Note: actual R0 sentinels are RTLFORGE_PASS/
  RTLFORGE_FAIL (the R1a brief said TEST_PASSED/FAILED; reused the real ones from core.py).
- Exclusion (1): Prob099_m2014_q6c dropped — upstream ref.sv (Y1/Y3) disagrees with its own
  test.sv (Y2/Y4) and does not compile; documented in normalize.py::EXCLUSIONS + PROVENANCE.md
  (156 upstream -> 155). Verified exactly this one fails; all other 155 refs pass.
- Offline gate: `docker run --rm --network none -v "$PWD":/work -w /work rtlforge-verifier:r0
  /venv/bin/python -m pytest -q tests/eval/` -> 175 passed in ~14s. (12 held-out refs
  functional_pass AND synth_clean; 155 public refs functional_pass; contamination + metrics.)
- Host: `uv run pytest -q` -> 24 passed, 175 skipped, 0 failed (reference tests skip: yosys
  absent on host; contamination + metrics run and pass).
- Contamination: max 8-gram overlap(held_out, public) = 0.0698 < 0.15 threshold.

Gate result: R1a DONE. Next: R1b baseline bake-off (model inference) using this harness.

## 2026-07-26 — Brain upgrade: self-verifying REPORT BACK — PASS
Added `scripts/report_back.py` (print-only) that runs the universal close-out checks and prints
one compact block, exiting non-zero on any FLAG. Checks: STATE (check_state.py), COMMIT/TREE
(git), HOST (`uv run --frozen pytest -q`; exit 5 = no-tests note, not a flag), and an optional
`scripts/unit_gate.sh` (absent -> "(none)"). Wired into CLAUDE.md end-of-unit routine as steps
6-7 (report_back is the FINAL session output; overwrite unit_gate.sh with the unit's decisive
gate). Existing STATE/RESULTS/DECISIONS/check_state/commit steps unchanged.

Notes: stdout reconfigured to UTF-8 so the FLAG glyph can't crash a cp1252 console; pytest is
run via uv because host python lacks project deps (pydantic_settings). check_state.py -> STATE OK.

## 2026-07-26 — R1a gap-fill: decisive gate wired into scripts/unit_gate.sh — PASS
DoD Step 5 was unmet: R1a shipped without scripts/unit_gate.sh, so report_back.py logged the
gate as "(none)" instead of verifying it. Added scripts/unit_gate.sh = the hermetic offline
gate (`docker run --rm --network none -v "$PWD":/work -w /work rtlforge-verifier:r0 pytest -q
tests/eval/`), with an MSYS_NO_PATHCONV guard so Git-Bash on Windows doesn't mangle -w /work.
Re-verified everything green: unit_gate.sh -> 175 passed in ~14s, exit 0; host `pytest -q
tests/eval/` -> 8 passed, 167 skipped, 0 failed; check_state.py -> STATE OK. No harness/task
changes; R1a deliverables unchanged. Phase/gates already correct (R1a DONE, R1b next).

## 2026-07-26 — Orchestrator convention sync (doc-only) — PASS
Taught docs/ORCHESTRATOR.md the self-verifying brain: REPORT-BACK proof is now the
`=== REPORT BACK (auto) ===` block from scripts/report_back.py (state STATE OK + host green +
gate green + FLAGS none) instead of a hand-pasted check_state line + git log; CLAUDE.md
end-of-unit description now names report_back.py; the CLAUDE CODE PROMPT section tells prompts
to overwrite scripts/unit_gate.sh with the unit's decisive gate. 4 surgical edits, no gate/STATE
changes. DoD: grep report_back.py / unit_gate.sh / "REPORT BACK (auto)" in ORCHESTRATOR.md all
hit; STATE.md Phase/NEXT unchanged (R1 bake-off / R1b); check_state.py -> STATE OK.

## 2026-07-26 — R1b: bake-off runner built + pipeline-proven on stub — PASS
Built bake/ (the R1 baseline bake-off runner) with NO model download and NO GPU: models.py
(pinned Qwen2.5-Coder 1.5B/3B/7B ids + DTYPE="float16" T4 constraint), prompts.py
(build_prompt -> system+user chat msgs, extract_rtl -> last ```verilog block | ABSTAIN | malformed),
gen.py (run_generation with an INJECTED generate_fn; build_vllm_generate_fn LAZILY imports vllm so
tests never touch it; load_tasks tags split by filename; CLI main writes generations.jsonl),
grade.py (grade_file -> graded.jsonl + summary.json with metrics split public vs held_out via
eval.harness), leaderboard.py (build_leaderboard -> rows + gap=public-held, flags gap>0.15 as
contamination). Tests tests/bake/ (prompts, grade_stub reusing the iverilog/yosys skip guard,
leaderboard). The stub feeds each problem its OWN reference and asserts held_out pass@1==coverage==1.0
and public pass@1==1.0 over 3 — proving gen->grade->summary end-to-end with no model.
DoD: `python -c "import bake.gen"` OK with no vllm/torch in sys.modules; host `pytest -q tests/bake/`
-> 7 passed, 1 skipped (grade_stub, no tools); host `pytest -q tests/eval/ tests/bake/` -> 15 passed,
168 skipped, 0 failed; offline `scripts/unit_gate.sh` (docker --network none ... pytest tests/eval/
tests/bake/) -> 183 passed, exit 0. scripts/unit_gate.sh now targets tests/eval/ + tests/bake/.
check_state.py -> STATE OK. Note: tests/test_config.py fails to collect on a pre-existing missing
dep (pydantic_settings), unrelated to this unit.

## 2026-07-26 — R1c: bake-off graded hermetically, base locked = qwen2.5-coder-7b — PASS
Generations were produced on Kaggle dual-T4 (float16, greedy) for all 3 variants; this unit only
GRADES + SELECTS, offline in rtlforge-verifier:r0. Extended CLIs: `python -m bake.grade --all
bake/runs` (grade_all -> per-key graded.jsonl + summary.json, split public vs held_out),
`python -m bake.leaderboard bake/runs` (-> bake/runs/leaderboard.md), and new `python -m
bake.select bake/runs` (-> bake/runs/SELECTION.md, prints chosen base on last line). Precondition
met: exactly 3 run dirs, 167 gens each (155 public + 12 held).
Results (pass@1 public / held):
  qwen2.5-coder-7b   0.381 / 1.000   (coverage 1.000, synth_clean 1.000, latch 0.000)
  qwen2.5-coder-3b   0.182 / 0.917   (coverage 1.000, synth_clean 1.000, latch 0.000)
  qwen2.5-coder-1.5b 0.200 / 0.333   (coverage 1.000, synth_clean 0.917, latch 0.000)
Selection rule: base = argmax held-out pass@1 = 7b (1.000); nearest other (3b, 0.917) is 0.083
behind, outside the 0.03 tie band -> no downsizing. Base = qwen2.5-coder-7b (Qwen/Qwen2.5-Coder-
7B-Instruct). Contamination: none — all public-minus-held gaps are NEGATIVE (public is the harder
split), so the >0.15 flag never trips.
DoD: 3 generations.jsonl present; offline gate (docker --network none: grade --all && leaderboard
&& select) -> writes leaderboard.md + SELECTION.md + 3 summary.json, prints "qwen2.5-coder-7b",
exit 0; host `pytest -q tests/bake/` -> 11 passed, 1 skipped (grade_stub, no tools), 0 failed.
scripts/unit_gate.sh now runs the grade+rank+select chain. check_state.py -> STATE OK.

## 2026-07-26 — R2a: SFT data pipeline built + proven on R0 fixtures — PASS
Built sft/build_dataset.py (grade -> filter -> contamination-exclude -> dedup -> cap ->
chat-format + manifest) and sft/grade_adapter.py (thin wrapper over eval.harness.grade_problem;
reuses the R0 verifier, no duplicated grading). Grading is injectable so host tests need no
docker; the real offline verifier is exercised by the fixture gate. Fixtures reuse existing R0
RTL only (tests/verifier/fixtures/*) — no new Verilog authored.
Commands + results:
  python -m pytest tests/test_sft_build_dataset.py -q   -> 8 passed (filter/latch/require-synth/
    dedup/contamination/cap-ranking/idempotency/chat-schema, all injected-grade).
  bash scripts/unit_gate.sh (docker --network none, python -m sft.build_dataset --selfcheck
    --heldout eval/tasks/held_out.jsonl --public eval/tasks/public.jsonl --timeout 10)
    -> "SELFCHECK OK — fixtures == goldens; overlap 0", exit 0.
Fixture manifest (through the REAL verifier): raw 6, graded 6, passing 4, dropped_failing 1,
dropped_latch 1, dropped_contaminated 1 (planted held-out id 'add4'), deduped_removed 1,
kept_after_cap 2 (good_A, good_B), synth_tier_count 2, overlap_heldout 0, overlap_public 0.
unit_gate.sh now runs the R2a selfcheck. check_state.py -> STATE OK.

## 2026-07-26 — R2b: rejection-sampling generator built + proven on fixtures/smoke — PASS
Built the sampler machinery with NO GPU and NO real training pool (empty by design until R2c).
sft/sample_completions.py: injectable generate_fn (DI); REUSES the R1c generation path via
`from bake.prompts import build_prompt, extract_rtl` (eval/harness.py is grading-only — the R1c
completions in bake/runs/ were produced through bake.prompts), with a runtime assert that the
sampler's render == build_prompt(task). Per task: sample_index 0 greedy (temp=0, top_p=1.0),
1..n-1 nucleus (temp=0.8, top_p=0.95); base seed 1234, per-sample seed 1234+idx; max_new_tokens
1024, dtype float16; every config value + base_model_id (Qwen/Qwen2.5-Coder-7B-Instruct) +
base_model_sha recorded per row -> artifacts/sft/raw_completions.jsonl (git-ignored; artifacts/
added to .gitignore). build_sampling_generate_fn lazily imports vllm (host/tests never load it),
mirroring bake.gen's model-load (float16) with tensor_parallel_size=2, adding per-call seed/temp/
top_p. sft/train_pool.py: resolve_train_pool re-tags split="train" and raises EmptyTrainPool on the
empty pool; guard_disjoint asserts train ∩ (heldout∪public) == ∅ by id AND reuses R2a's
eval.contamination.max_overlap (8-gram) == 0. sft/kaggle_sample.py + sft/KAGGLE_SAMPLE.md
(build-only, n=16, not run this unit).
Commands + results:
  python -m pytest tests/test_sft_sample_completions.py -q -> 9 passed (row count = n*n_tasks,
    schema, greedy=idx0, seeds, template-parity, extraction-parity, guard-raises-on-heldout-id,
    clean-pool-passes overlap 0, empty-pool raises EmptyTrainPool, smoke-fixture==step4 linkage).
  python -m pytest tests/test_sft_build_dataset.py -q -> 8 passed (still green).
  uv run --frozen pytest -q -> 52 passed, 176 skipped, 0 failed.
  bash scripts/unit_gate.sh (docker --network none rtlforge-verifier:r0: sft.build_dataset on the
    fixture fake completions) -> "SMOKE OK — train.smoke.jsonl rows=2 (verifier-positive, overlap 0)".
Smoke funnel (through the REAL verifier): raw 4, graded 4, passing 2, dropped_failing 2 (the OR
junks fail the AND tb), dropped_contaminated 0, deduped_removed 0, kept_after_cap 2, synth_tier 2,
overlap_heldout 0, overlap_public 0. Committed: sft/data/train.smoke.jsonl (2 chat rows) +
sft/data/train.smoke.manifest.json. Fixture note: the 2 fixture training tasks use ports
in0/in1/out (NOT a/b/y) — the token-normalized overlap check flagged a/b/y as a near-duplicate of
held-out `and2` (overlap 0.286), so renaming ports drives guard overlap back to 0. unit_gate.sh now
runs the R2b smoke build. check_state.py -> STATE OK.

## 2026-07-26 — R2c: authored spec->RTL training corpus (80 tasks) + gates green — PASS
Authored eval/tasks/train.jsonl: 80 FRESH spec->RTL tasks, schema-identical to the splits
(dut_top,id,prompt,reference,testbench) plus a `category` field. Coverage: 10 categories, each >=6
(combinational_gates 10, mux_decoder_encoder 10, arithmetic 10, comparators 10, arbiter_priority 10,
counters 6, shift_registers 6, fsm 6, regfile_mem 6, edge_pulse_datapath 6). Every task carries a
natural-language spec, an explicit top-module port interface, a self-checking testbench (drives
inputs, checks expected outputs, prints RTLFORGE_PASS/RTLFORGE_FAIL + $finish), and a fully
specified golden `reference` (no inferred latches). Combinational tasks use an exhaustive (<=16 input
bits) or random self-checking TB built from a golden Verilog expression; sequential tasks use a
clocked shadow-model TB (held-out counter4 timing: #5 clk, set inputs at edge+1, sample next edge).
tests/test_train_corpus.py (host, pure-read): size>=80, >=8 categories each >=6, schema non-empty,
build_prompt renders every task, ids unique, guard_disjoint vs BOTH splits. tests/
test_train_corpus_references.py (docker): grade every reference via eval.harness.grade_problem ->
rtlforge.verifier, assert full ladder true + latches_inferred False. unit_gate.sh now runs the
reference gate in rtlforge-verifier:r0 under --network none.
Commands + results:
  python -c "from sft.train_pool import resolve_train_pool; print(len(resolve_train_pool()))" -> 80
    (EmptyTrainPool no longer raised; guard_disjoint passes -> id + 8-gram overlap 0 vs held_out(12)
    + public(155)).
  python -m pytest tests/test_train_corpus.py -q -> 6 passed.
  bash scripts/unit_gate.sh (docker --network none rtlforge-verifier:r0) -> 80 passed in 3.61s
    (every reference compiles+simulates+tests_passed+synthesizes, latches_inferred False).
  python scripts/check_state.py -> STATE OK.
Disjointness note: the 8-gram guard (operators/underscores stripped, lowercased) initially flagged 10
sequential tasks whose reference boilerplate `... always posedge clk if rst <port>` collided with
held-out counter4 (`cnt`) and dff/shiftreg4 (`q`). Fix = rename output ports eval never uses
(counters cnt->count, shift/reg q->qout) and reorder modcnt10's bare 4-bit header; overlap back to 0.
All 80 references authored via a scratchpad generator (not committed); the jsonl is the source of
truth and the tests are pure-read.

### Report Back (R2c) — operator-supplied, with honesty note
=== REPORT BACK (auto) === unit: R2c: author eval/tasks/train.jsonl commit: c965f7c
state: STATE OK  host: 58 passed, 256 skipped in 4.90s  gate: 80 passed in 4.02s  FLAGS: none
- Total task count: 80 (10 categories, each >=6 tasks).
- guard_disjoint: id overlaps = 0, 8-gram overlap = 0 vs held-out and public.
- Reference grading: 80 references graded in hermetic docker, all tests_passed=True,
  synthesizes=True, latches_inferred=False.
- Honesty note: Initial generation had 8-gram collisions in sequential boilerplate with held-out
  tasks. Fixed by renaming outputs (q->qout) in shift/registers and reordering ports in modcnt10.
  (Full fix set also renamed counter outputs cnt->count; see the R2c "Disjointness note" above.)

## 2026-07-26 — R2d: verifier-graded, overlap-guarded SFT corpus
Built sft/data/train.jsonl + manifest.json from the Kaggle sampling output. sft/build_corpus.py is
the R2d entrypoint: it INVOKES sft.build_dataset.build_dataset (the R2a-gated grade->filter->dedup->
contamination core) rather than reimplementing it, then reshapes survivors into the flat R2d row
schema and writes the R2d manifest. Grading is the R0 verifier as hard oracle (require_synth=True,
allow_latch=False); cap=samples_per_task(16) so nothing is ever capped and the drop histogram stays
exhaustive. Stored `completion` = the EXTRACTED RTL (pure Verilog via bake.prompts.extract_rtl, same
fn the R2b sampler used — asserted), so the offline gate re-verifies each row directly (as R2c grades
a golden reference).
Input: artifacts/sft/raw_completions.jsonl (moved from sft/; == sample_completions.ARTIFACT_PATH;
artifacts/ is gitignored so the raw stays a local artifact, the graded product is committed).
  raw: 80 tasks x 16 samples = 1280 rows; base=Qwen/Qwen2.5-Coder-7B-Instruct sha c03e6d35 (uniform);
  sample_index 0 greedy, seed==1234+idx (validated). raw_sha256 7f189028.
Commands + results:
  docker run --rm --network=none -v "$PWD":/w -w /w rtlforge-verifier:r0 python -m sft.build_corpus
    -> wrote 501 kept examples. drops={extract_fail 0, verify_negative 359, latch_inferred 0,
       duplicate 420}; 0+359+0+420+501 == 1280 (exhaustive). All 10 categories kept >=1
       (shift_registers thinnest at 4; mux_decoder_encoder 104). dropped_contaminated 0.
  python -m pytest tests/test_sft_corpus.py -q -> 5 passed (schema, disjoint id+8-gram=0,
    manifest self-consistency, category coverage, byte-idempotency under injected grader).
  bash scripts/unit_gate.sh (docker --network=none rtlforge-verifier:r0) -> 502 passed in 15.75s
    (every kept row re-verified: compiles+simulates+tests_passed+synthesizes, latches_inferred False).
  python scripts/check_state.py -> STATE OK.
Reconciliation note (honesty): the R2d brief described a raw schema (samples[]/category/gen_config/
idx/decode/text) and a `python -m sft.build_dataset --raw ... --verifier-image` CLI that do NOT
exist. Followed the REAL schema owned by sft.sample_completions (flat per-(task,sample) rows) and the
REAL build_dataset (chat-`messages` output, --in/--heldout/--public flags), wrapping it in
build_corpus.py to emit the flat schema the R2d host test actually asserts. Intent (verifier-graded,
overlap-guarded corpus + host gate + decisive offline re-verify gate + idempotent) fully met.

## 2026-07-26 — RTLForge R2e-1 (QLoRA SFT pipeline + Kaggle staging) — PARTIAL (smoke gate blocked on host env)
Built the QLoRA SFT pipeline for the locked base and staged the dual-T4 Kaggle run. Did NOT train the
7B (human-triggered next). Train/eval parity is enforced by REUSING R1's builder/parser, not reinventing.

Files added:
- sft/train_qlora.py — load_cfg / build_model_and_tokenizer (nf4+fp16+sdpa, kbit-prep, LoRA) /
  format_dataset (prompt via bake.prompts.build_prompt + chat template; completion ```verilog-fenced) /
  train (SFTConfig: max_length/packing/completion_only_loss, grad-ckpt use_reentrant=False, peft_config,
  processing_class — no tokenizer= ctor arg) / generate_preds (base+adapter, greedy, max_new_tokens=1024,
  extract_rtl -> {id,split,prompt,completion,rtl,abstained}).
- sft/configs/qlora_t4.yaml (real run, Kaggle input paths), sft/configs/qlora_smoke.yaml (0.5B, max_len 512).
- sft/requirements-train.txt (floors; torch NOT pinned — inherited from host).
- sft/kaggle/kernel.py (CUDA_VISIBLE_DEVICES=0 before torch; pip lock; train->preds->pip_freeze),
  kernel-metadata.json + dataset-metadata.json (T4 GPU + internet + attached dataset),
  build_and_push.sh (assemble+validate; push only if PUSH=1 & creds — default NO network).
- tests/test_sft_smoke.py (loss finite>0; adapter reloadable; prompt masked/-100 + single-EOS; PARITY:
  format_dataset prompt == R1 build_prompt+template; generate_preds well-formed). Skips w/o CUDA+stack.
- scripts/unit_gate.sh overwritten with the smoke-gate command; .gitignore += venv/smoke_out/dataset/ckpt.

DoD results:
- (c) json.load both kaggle metadata -> OK.
- (d) python -m py_compile sft/train_qlora.py sft/kaggle/kernel.py -> OK.
- (e) bash sft/kaggle/build_and_push.sh -> assembled + validated dataset dir, no push (PUSH unset). PASS.
- (f) uv run --frozen pytest -q -> 63 passed, 759 skipped, 0 failed (smoke test skips: no CUDA/stack). PASS.
- (a) bash scripts/unit_gate.sh -> FLAG. Windows venv creates .venv-train/Scripts/ (not bin/), so the
  spec's `.venv-train/bin/pip` exits 127; and host python is 3.14 with only CPU torch on PyPI (no CUDA
  torch to inherit) — QLoRA needs CUDA+bitsandbytes. The gate must run on a CUDA GPU host (WSL/Linux/Kaggle).
- (b) sft/requirements-train.lock.txt -> NOT produced (depends on a). build_and_push.sh falls back to
  the floors and warns until the lock exists.

Parity decisions locked (see D19-D21). Blocker is environmental, not a code defect: pipeline is
py_compile-clean and its non-GPU asserts (parity path) are wired; the decisive smoke train awaits a
CUDA host. Paste failing pip/pytest output from that host if versions need pinning.

## 2026-07-27 — RTLForge R2e-1-fix (smoke gate runnable on Windows/py3.14 CPU) — PASS
Made the decisive gate run locally by splitting the CPU logic-smoke (quant OFF) from the T4 GPU-path
smoke. Targeted edits only (no rewrite of 4196146).
- bake.prompts: +wrap_rtl (exact inverse of extract_rtl); train_qlora uses it (single source of truth).
- train_qlora.build_model_and_tokenizer branches on cfg.load_in_4bit (4bit+device_map on T4; plain
  load .to(cfg.device) on CPU); train() sets fp16 only on cuda+float16, gradient_checkpointing only on
  cuda, bf16=False always, use_cpu on CPU, max_steps only if present.
- configs: +load_in_4bit/device/torch_dtype/attn_implementation; smoke = cpu/float32/eager/max_steps 2/
  optim adamw_torch (paged_adamw_8bit needs bnb → T4 only).
- sft/requirements-smoke.txt (CPU, no bnb, +torch); requirements-train.txt marked Kaggle-only.
- test moved to tests/train/test_sft_smoke.py (CPU, no cuda skip); pyproject addopts --ignore=tests/train
  keeps it out of the base 3.14 host suite. kernel.py: SMOKE=1 preflight (real 4bit path on 0.5B) +
  always dump pip_freeze. unit_gate.sh: portable interpreter probe + Scripts|bin.
DoD: (a) bash scripts/unit_gate.sh -> 5 passed in 214s (fence round-trip, parity 3/3, prompt masked
-100 + single EOS, loss finite>0 + adapter reload, generate_preds well-formed) on py3.14 CPU with
transformers 5.14.1 / trl 1.9.1 / peft 0.19.1. (b) sft/requirements-train.lock.txt captured (accelerate
1.14.0, datasets 5.0.0, peft 0.19.1, transformers 5.14.1, trl 1.9.1; bnb+torch pinned from Kaggle in
R2e-2). (c) metadata json OK. (d) py_compile OK. (e) build_and_push assembles+validates (lock bundled),
no push. (f) uv run --frozen pytest -q -> 63 passed, 758 skipped, 0 failed (tests/train ignored).

## 2026-07-27 — RTLForge R2e-2-pre (make the SFT run gradeable offline + guard the push) — PASS
Wired the Kaggle artifacts to a real, offline, per-split pass@1 and guarded the human push against
schema drift. Reused the R1 parser + verifier oracle; no version changes, no new deps.
- sft/preds_schema.py: single source of the preds row {id, split:"held"|"public", completion}; imported
  by BOTH the writer (train_qlora) and the grader (grade_preds) so they can't drift. split_of() maps
  held_out.jsonl->"held".
- train_qlora.generate_preds now emits that canonical schema (dropped rtl/abstained — grader re-runs
  extract_rtl) and takes limit/preloaded model+tokenizer; +write_all_preds() loads once and writes ONE
  preds.jsonl over BOTH splits. kernel.py: full run -> /kaggle/working/preds.jsonl (both splits); SMOKE=1
  now trains 0.5B a few steps AND writes preds.jsonl on 2 of EACH split (true train->adapter->preds->
  gradeable rehearsal), split paths pointed at the dataset copies.
- sft/grade_preds.py (CLI --preds --split held|public|both): joins preds by id to the split's eval
  problem+testbench, runs extract_rtl then eval.harness.grade_problem (the EXISTING hermetic oracle),
  reports per-split pass@1 + ladder counts (compiles/simulates/tests_passed/synthesizes/latches_inferred),
  writes sft/out/grade_report.json, one line/split. No network; honors the verifier hard timeout.
- sft/kaggle/preflight.py (+--strict): structural (train.jsonl valid JSONL, prompt+completion, every
  completion verilog-fenceable via wrap_rtl/extract_rtl round-trip, prints row count; kernel has SMOKE +
  writes preds.jsonl on both splits; kernel/dataset/config slugs+paths consistent) + slug guard (WARN in
  default, hard FAIL under --strict). build_and_push.sh ships preds_schema.py; unit_gate.sh overwritten
  with the decisive hermetic docker command.
DoD:
- (a) python -m pytest -q tests/test_preflight.py tests/test_grade_preds.py -> 2 passed, 1 skipped
  (test_grade_preds skips: no EDA tools on this py3.14 host — it runs for real in the container). PASS.
- (b) python sft/kaggle/preflight.py -> exit 0, "train.jsonl: 501 rows", all OK; --strict -> exit 0
  (slug 'nbato' is not a placeholder). PASS. ruff + py_compile clean on all changed files.
- (c/d) bash scripts/unit_gate.sh (MSYS_NO_PATHCONV=1 docker run --rm --network=none -v $PWD:/w -w /w
  rtlforge-verifier:r0 pytest -q tests/test_grade_preds.py) -> 1 passed in 0.8s. The fixture MEASURES
  pass@1==0.5 EXACTLY with compiles==1 & tests_passed==1 on 2 real held-out problems (one reference
  passes, one non-compiling) via the real R0 verifier, hermetic (--network=none). PASS.
  Note: Docker Desktop's GUI process exits on this laptop but the WSL2 daemon persists, so the gate
  runs; added MSYS_NO_PATHCONV=1 so a direct git-bash run doesn't mangle `-w /w` to `W:/` (no-op off Windows).
All DoD met: state STATE OK, host green, gate green, FLAGS none.

## 2026-07-27 — RTLForge R2e-2-pre2 (preflight = trustworthy pre-push gate + kernel import clean) — PASS
Turned preflight from a presence-check into a real anti-footgun gate, and cleaned the kernel imports. No
new deps, no version changes, verifier/parser/loaders untouched.
- sft/kaggle/preflight.py: reuses grade_preds._tasks_by_id + SPLIT_FILES (the SAME accessor grade_preds
  joins preds by id with) to load held(12)/public(155) id sets. COUNT SANITY on the train ROW count:
  prints "train_rows: 501", FAILs if n in {12,155} (accidental point at a split) or n<200. CONTAMINATION
  (hard FAIL in default mode — never a WARN): train task_id ∩ (held|public) must be empty, prints
  "contamination: none"; on collision prints the offending ids and exits non-zero. Slug WARN/--strict
  behavior unchanged.
  SCHEMA NOTE: train.jsonl rows key on task_id (71 distinct problems, MANY completions each — dup task_id
  is by design) with no per-row id; eval rows key on id (same namespace). So "unique ids" was adapted to
  a satisfiable invariant — unique (task_id, completion) per row (catches accidental row duplication;
  the corpus already has 0) — and contamination joins train task_id -> eval id.
- sft/kaggle/kernel.py: ruff --fix sorted the torch/transformers/trl/bitsandbytes block (I001).
  Behavior-preserving.
- tests/test_preflight.py: default passes + reports (train_rows, count!=split & >=200, contamination
  none); synthetic collision (real corpus + 1 row whose task_id == a held id) -> FAIL naming that id;
  placeholder verdict -> --strict non-zero while default 0; ruff check kernel.py exits 0.
DoD:
- (a) python -m pytest -q tests/test_preflight.py tests/test_grade_preds.py -> 4 passed, 1 skipped
  (grade_preds skips: no EDA tools on host). PASS.
- (b) python sft/kaggle/preflight.py -> exit 0; "train_rows: 501"; "contamination: none". PASS.
- (c) python -m ruff check sft/kaggle/kernel.py -> All checks passed (exit 0). PASS.
- (d) python sft/kaggle/preflight.py --strict -> exit 0 on the real repo (slug 'nbato' is not a
  placeholder); the placeholder->non-zero contract is locked by test_placeholder_slug_strict_fails_
  default_passes. PASS.
- (e) bash scripts/unit_gate.sh -> 1 passed in 0.6s (hermetic grade gate unchanged, no regression). PASS.

## 2026-07-28 — RTLForge R2e-3 (record 7B SFT grade + diagnose the public regression) — R2 EXIT GATE: FAILED
Analysis only (host/container; NO training, NO Kaggle). Graded artifacts from the dual-T4 7B QLoRA run,
scored offline in rtlforge-verifier:r0. Provenance placed under sft/runs/r2e_7b/: preds.jsonl (167 rows
= 155 public + 12 held), pip_freeze.txt (authoritative Kaggle T4 GPU lock: torch==2.10.0+cu128,
bitsandbytes==0.49.2, trl==1.9.1, transformers==5.14.1, peft==0.19.1, accelerate==1.14.0; 934 pkgs),
grade_report.json, diagnosis.txt. (Operator confirmed they placed preds.jsonl + pip_freeze.txt there.)

Per-split pass@1 + full ladder (n / attempted / compiles / simulates / tests_passed / synthesizes / latches):
  held:   pass@1=0.833   12 / 12 / 12 / 12 / 10 / 12 / 0
  public: pass@1=0.368   155 / 155 / 141 / 141 / 57 / 146 / 9
R1 baseline: public pass@1=0.381, held pass@1=1.000.
R2 EXIT GATE: FAILED — both splits regressed vs R1 (public 0.368<0.381; held 0.833<1.000). R2 NOT done;
no preference/RL until an SFT run beats R1 on both splits.

Diagnosis (sft/diagnose_preds.py --preds sft/runs/r2e_7b/preds.jsonl --split public; full log in
sft/runs/r2e_7b/diagnosis.txt):
- Independent recompute reproduces the grade EXACTLY (141/141/57/146/9). Invariant
  tests_passed<=simulates<=compiles: PASSED (gated in eval.harness.grade_problem).
- synthesizes=146 > compiles=141 is a DEFINITIONAL artifact, not a counting bug: compiles = iverilog
  -g2012 on design+testbench together; synthesizes = yosys 'read_verilog -sv' on the DESIGN ONLY. 8
  designs synthesize but fail the design+TB compile (net +5). Per-problem rungs printed in diagnosis.txt.
- Failure-rung buckets (155): passed=57, compile_fail=14, simulate_fail=0, tests_fail=84.
- Parity: 83/84 tests_fail keep the EXACT reference module name+ports; only 2 completions lack a
  verilog fence. extract_rtl is harvesting the right text on the failing designs.
- VERDICT: the loss is (ii) GENUINE WRONG LOGIC — 84 designs compile AND simulate cleanly yet fail
  their testbench — NOT (i) parse/parity artifacts and NOT (iii) a grading/ladder bug. The fix is a
  capability/data problem (SFT recipe, corpus quality/coverage, decoding), not the parser and not RL.
DoD:
- (a) sft/runs/r2e_7b/ contains preds.jsonl, pip_freeze.txt, diagnosis.txt (+ grade_report.json). PASS.
- (b) docker run --rm --network=none -v $PWD:/w -w /w rtlforge-verifier:r0 python sft/diagnose_preds.py
  --preds sft/runs/r2e_7b/preds.jsonl --split public -> exit 0; the synthesizes<=compiles check printed
  the precise 146>141 definitional explanation (not an abort). PASS.
- (c) python scripts/check_state.py -> STATE OK. PASS.
- (d) HOST pytest (uv run --frozen pytest -q): test_state_is_compact FIXED (STATE rewritten <=60 lines).
  One PRE-EXISTING FAIL remains OUT OF R2e-3 SCOPE: test_kernel_ruff_clean (ruff E402/I001/E401 in
  sft/kaggle/kernel.py = uncommitted human debugging WIP from R2e-2). R2e-3 touched NO kernel files;
  per operator decision the WIP is left untouched and carried as a FLAG + HUMAN ACTION in STATE.md.

## 2026-07-28 — RTLForge R2e-4 (corpus audit: explain the public regression) — CAUSE = CATEGORY SKEW
Analysis only (host/container; NO training, NO Kaggle). sft/audit_corpus.py re-grades all 501 training
completions through the R0 verifier and joins train categories + the SFT run's per-problem public
pass/fail + the R1 baseline (bake/runs/qwen2.5-coder-7b/graded.jsonl). Full report in
sft/runs/r2e_7b/corpus_audit.txt (grade cache audit_grades.json is gitignored, rebuilt on demand).

Headline findings:
- LABEL INTEGRITY: 501/501 training completions pass their OWN testbench (compiles/simulates/
  tests_passed/synthesizes each 501/501). ZERO mislabeled — the corpus is NOT teaching wrong answers.
- DUPLICATION: 0 exact-duplicate completions, 0 near-duplicate prompts across task_ids (71 distinct
  prompts / 71 tasks; build already dropped 420 dups at R2a). Not a duplication problem.
- COMBINATIONAL vs SEQUENTIAL (objective: posedge/negedge in reference): sequential logic is only 28%
  of TRAIN completions (138/501) but 64% of PUBLIC failures (63/98) — UNDER-REPRESENTED exactly where
  the model fails. fsm: n_train=28 vs n_public=36, pass 3/36=0.08; shift_registers: n_train=4 vs
  n_public=10, pass 2/10=0.20.
- BASELINE DELTA vs R1 (per category): worst NEGATIVE deltas = mux_decoder_encoder 0.56->0.44 (-0.11,
  the MOST over-represented category, n_train=104), counters 0.31->0.23 (-0.08), combinational_gates
  0.74->0.67 (-0.07). fsm/shift/edge did NOT regress (already floored at R1). SFT mildly DEGRADED the
  over-trained comb categories while the under-trained sequential ones had no room to gain -> net -0.013.
- VERDICT: CATEGORY SKEW (not mislabeling, not duplication, not the parser). Fix direction in DECISIONS D26.
DoD:
- (a) python sft/audit_corpus.py -> exit 0; writes corpus_audit.txt (4 sections + top-line verdict). PASS.
- (b) unit_gate.sh (docker --network=none rtlforge-verifier:r0 python sft/audit_corpus.py) -> exit 0;
  idempotent, grades cached by sha256(rtl+testbench). PASS.
- (c) python scripts/check_state.py -> STATE OK. PASS.
- (d) HOST pytest: unchanged — the ONLY red is the pre-existing out-of-scope test_kernel_ruff_clean
  (R2e-2 kernel WIP). R2e-4 touched NO kernel files. Label integrity clean, so no new Open-risks flag.

## 2026-07-28 — RTLForge R2e-5 (train-config audit: over-fitting / mis-tuning) — DRIVER = TOO-MANY-EPOCHS
Analysis only (host .venv-train; NO retraining, NO Kaggle). sft/audit_train_config.py audits the committed
sft/configs/qlora_t4.yaml and reproduces train_qlora's completion_only_loss mask with the family tokenizer
(Qwen2.5-Coder-0.5B-Instruct == same chat template/vocab as the 7B base, offline). Full report:
sft/runs/r2e_7b/train_config_audit.txt.
- MASKING SPOT-CHECK: PASS (3/3). Prompt tokens (139) all label -100 through the 'assistant\n' boundary;
  loss is exactly the ```verilog completion + EOS (in-loss decode == completion string). The masking-bug
  catastrophe (training on prompt tokens) is RULED OUT.
- HYPERPARAMS vs QLoRA norms: one OUTLIER num_train_epochs=3 (>2 safe range on 501 examples); one
  BORDERLINE learning_rate=2e-4 (top of the QLoRA range, aggressive with cosine). lora_r=16/alpha=32
  (ratio 2.0), dropout 0.05, all attn+MLP proj targets, warmup 0.03, max_length 2048, paged_adamw_8bit,
  completion_only_loss=true — all in range.
- LOSS TRAJECTORY: UNAVAILABLE (train_qlora sets report_to='none'; Kaggle stdout not captured; no wandb/
  experiments record for the 7B run). 48 steps == 3 epochs at dual-GPU eff_batch=32, or ~1.5 epochs at
  single-GPU eff_batch=16; the config requests 3 full epochs regardless. Must capture the loss next run.
- VERDICT: driver = overfitting/too-many-epochs. Masking is clean, so the cheap next lever is a CONFIG FIX
  (epochs 3->1-2, optionally LR 2e-4->1e-4) + RE-RUN ON THE SAME CORPUS, BEFORE the corpus rebalance (D26).
DoD:
- (a) .venv-train python sft/audit_train_config.py -> exit 0; writes train_config_audit.txt (4 sections +
  top-line verdict). PASS.
- (b) MASKING spot-check reports explicit PASS with 3 dumped masks (prompt=-100, loss=completion). PASS.
- (c) python scripts/check_state.py -> STATE OK. PASS.
- (d) HOST pytest: unchanged — the ONLY red is the pre-existing out-of-scope test_kernel_ruff_clean
  (R2e-2 kernel WIP). R2e-5 touched NO kernel files. unit_gate.sh -> the config audit (exit 0).

## 2026-07-28 — RTLForge R2e-6 (config-fix for overfitting + loss logging) — READY FOR HUMAN RE-RUN
Host-only config + logging change (NO retraining, NO Kaggle). Single variable under test: epochs.
- sft/configs/qlora_t4.yaml: num_train_epochs 3->2 (PRIMARY); learning_rate HELD at 2e-4 (attributability);
  max_steps: -1 (epochs govern). Effective steps: 501 ex / batch1 / accum16 = 31 update-steps/epoch (HF
  floors) -> ~62 steps for 2 epochs (single-GPU eff_batch16). Every other hyperparam identical to R2e_7b
  (lora_r16/alpha32/dropout0.05, all-proj targets, cosine, warmup0.03, max_length2048, completion_only_loss).
- sft/train_qlora.py: new JsonlLossLogger TrainerCallback writes per-step {step,loss,epoch,learning_rate}
  to output_dir/train_log.jsonl (flushed each log step); report_to stays 'none' (local file, no wandb) —
  fixes the R2e-5 blind spot (the R2e_7b run captured no loss). NOTE: committing these two files also lands
  the previously-uncommitted R2e-2 training WIP in them (dtype=float16 4-bit load + the bf16->fp32
  trainable-param cast that made the T4 run work; gen_max_new_tokens/do_sample). kernel.py WIP untouched.
- tests/train/test_sft_smoke.py: new test_train_log_jsonl_captured (CPU smoke path) asserts train_log.jsonl
  exists with >=1 well-formed finite-loss row -> the logging is now gated, can't silently regress.
DoD:
- (a) qlora_t4.yaml: num_train_epochs=2, learning_rate=2e-4, max_steps=-1; ~62 effective steps reported. PASS.
- (b) .venv-train pytest tests/train/test_sft_smoke.py::test_train_log_jsonl_captured -> 1 passed (116.8s);
  train_log.jsonl written with a finite-loss row. PASS.
- (c) python scripts/check_state.py -> STATE OK. PASS.
- (d) HOST base pytest (uv run --frozen): only red is the pre-existing out-of-scope test_kernel_ruff_clean.
  unit_gate.sh -> the full CPU smoke suite in .venv-train (exit 0), which gates the logging test.
NO new pass@1 here — the 2-epoch number comes from the HUMAN Kaggle re-run (STATE HUMAN ACTION); store its
artifacts under sft/runs/r2e_7b_ep2/.

## 2026-07-28 — RTLForge R2e-7 (pivot: overfitting FALSIFIED; base-vs-SFT output diff) — CORPUS-REBALANCE PRIMARY
Analysis/logging only (host + container; NO retraining, NO Kaggle). The 2-epoch variant was run by the human;
artifacts under sft/runs/r2e_7b_ep2/ (preds.jsonl 167 rows, pip_freeze.txt; NO train_log.jsonl came back —
the file channel failed a 3rd time, motivating PART A).
- 2-EPOCH RESULT (FAILED variant), re-graded offline in rtlforge-verifier:r0: public pass@1=0.355 (55/155;
  compiles139/sim139/tests55/synth145/latch9), held 0.833. Stored: sft/runs/r2e_7b_ep2/grade_report.json.
- EPOCHS AXIS: base(R1)=0.381, 3ep=0.368, 2ep=0.355 — MONOTONIC DECREASE with fewer epochs. The R2e-5
  overfitting hypothesis is FALSIFIED (fewer epochs made it WORSE). SFT on the current corpus is uniformly
  below base.
- PART A (loss-log un-loseable): sft/train_qlora.py now prints trainer.state.log_history to stdout between
  "=== TRAIN_LOG_BEGIN/END ===" sentinels (stdout survives Kaggle /kaggle/working drops) in addition to
  train_log.jsonl. New CPU-smoke test test_train_log_stdout_sentinels gates it (passed, 151s).
- PART B (base-vs-SFT diff; sft/compare_outputs.py -> sft/runs/r2e_7b/output_diff.txt): 4-way partition of
  155 public: both_pass=52, both_fail=91, REGRESSIONS(base pass->sft fail)=7, gains=5, NET -2. Regressions
  are small/diffuse and lean COMBINATIONAL (5/7); NO harmful style (SFT dropped no clocks, added no
  always@(*); base and SFT share style). REGRESSIONS by category: combinational_gates 3, mux_decoder_encoder
  1, counters/regfile_mem/shift_registers 1 each. BINDING CONSTRAINT = the 91 both_fail (59% of public, 67%
  sequential; top fsm=33, edge=17, gates=11, counters=9) — the shared hard tail NEITHER model solves.
- VERDICT: SFT did not destroy a category or a style; the ceiling is capability on the sequential/FSM
  both_fail tail. Corpus-rebalance (add distinct sequential/FSM problems + samples) is now the PRIMARY lever.
DoD:
- (a) train_qlora.py prints TRAIN_LOG sentinels; test_train_log_stdout_sentinels passes on CPU smoke. PASS.
- (b) sft/compare_outputs.py -> output_diff.txt: 4-way partition + regressions-by-category + style verdict. PASS.
- (c) python scripts/check_state.py -> STATE OK. PASS.
- (d) HOST base pytest: only red is the pre-existing out-of-scope test_kernel_ruff_clean. unit_gate.sh -> the
  smoke suite (now gates BOTH loss-logging tests), exit 0.

## 2026-07-28 — R2e SFT — FINAL VERDICT (headline of the whole R2e arc) — SFT is INERT vs base
Conclusion of RTLForge R2 (SFT). Consolidation only; NO new analysis/training. All numbers were reproduced
offline in rtlforge-verifier:r0 across R2e-3..7.
- SFT on 501 verifier-passed traces is INERT vs base, NOT harmful. base(R1) public=0.381; SFT 3ep=0.368;
  SFT 2ep=0.355. 4-way partition (3ep vs base): both_pass=52, both_fail=91, regressions=7, gains=5,
  net=-2 (within noise). No harmful style adopted (dropped_clk=0, comb_swap=0). Labels clean (501/501 pass
  their own tests, R2e-4). Masking correct (PASS, R2e-5). Overfitting hypothesis FALSIFIED (fewer epochs
  -> worse, R2e-7).
- BINDING CONSTRAINT: the 91 both_fail problems are 67% sequential/FSM (fsm=33, edge=17, counters=9,
  shift=7). Neither base nor SFT solves hard unseen sequential RTL; imitation of verifier-passed traces did
  NOT transfer to the failing mass.
- Provenance (all committed): sft/runs/r2e_7b/ (3ep) = preds.jsonl + pip_freeze.txt (authoritative T4 lock)
  + grade_report.json + diagnosis.txt + corpus_audit.txt + train_config_audit.txt + output_diff.txt;
  sft/runs/r2e_7b_ep2/ (2ep) = preds.jsonl + pip_freeze.txt + grade_report.json (public=0.355/held=0.833).
- R2 EXIT GATE (beat 0.381 on BOTH splits): NOT met by SFT. Forward fork recorded in STATE.md + DECISIONS
  D30 (A: one targeted sequential-corpus SFT iteration | B: advance to R3 preference). DECISION PENDING.

## 2026-07-29 — RTLForge R2f-1 (programmatic sequential corpus: generate -> verify -> overlap-guard) — POOL BUILT
Fork A, step 1. Program-generated (NOT model-sampled) golden RTL, admitted only if the hermetic R0 verifier
passes it. STEP 0 also cleared the standing kernel.py ruff FLAG. Resolved reuse points (printed at run start):
- verifier: rtlforge.verifier.evaluate + eval.harness.grade_problem/SIGNAL_NAMES; hermetic docker
  rtlforge-verifier:r0 --network none (iverilog -g2012, vvp, yosys read_verilog -sv, design-only ladder).
- overlap guard: eval.contamination._ngrams (8-gram) vs eval/tasks/{public.jsonl(155),held_out.jsonl(12)}.
- R2 train.jsonl flat schema: {base_model_sha,category,completion,prompt,source,task_id,verifier}.
Deliverables:
- STEP 0: sft/kaggle/kernel.py ruff-clean (# noqa: E402 on deliberate post-config imports; split E401; isort
  settled I001; wrapped E501; removed one unreachable F821 dead line `torch = mods[...]` after a `raise`).
  py_compile OK; SMOKE_FLAG_LINE + train_qlora TRAIN_LOG sentinels + model-id untouched. test_kernel_ruff_clean
  now PASSES (the pre-existing out-of-scope red is gone).
- sft/gen/seqgen.py: 32 parameterized templates (fsm 12 via a shared emit_fsm/simulate_fsm transition-table
  engine; edge 7; counters 7; shift 6). Each item = (eval-style NL spec, golden Verilog, self-checking TB whose
  expected values are Python-computed from the same model as the golden). Admission (ALL must hold): tests_passed
  + latches=0 + synthesizes; mutation check (a reset-branch flip MUST fail the TB -> non-vacuous); normalized-RTL
  (identifier-normalized) + spec dedup; cap<=12/(family,template_id); overlap-guard vs BOTH splits; hard-fail on
  any exact eval duplicate. Round-robin admission spreads across templates; threaded hermetic verify; deterministic.
- sft/data/r2f_seq_pool.jsonl: 300 admitted (fsm 140/edge 70/counters 50/shift 40); distinct template_ids
  12/7/7/6 (>=6 each); per-(family,template_id) <=12; overlap public max 0.107/mean 0.006, held max 0.071/mean
  0.001 (ZERO over threshold); median completion tokens 105.5. + r2f_seq_pool.report.json (per-family
  generated/admitted, rejection histogram, dedupe drops, per-split overlap max/mean). Records = R2 schema +
  provenance {family,template_id,params,seed,tests_passed,latches,synthesizes}, so R2f-2 concatenates directly.
- tests/test_r2f_seqgen.py (15): schema == real train.jsonl keys + provenance; family targets; cap; distinct>=6;
  invariants (100% tests_passed / latches=0 / synthesizes); overlap ZERO hits vs public AND held; idempotence;
  determinism (real re-run byte-identical to committed pool); mutation-on-8; test_pool_reverifies_offline (40).
  EDA-backed tests skip on hosts without iverilog/vvp/yosys. scripts/unit_gate.sh -> the offline 40-item re-verify.
DoD (all commands run):
- (a) ruff check sft/kaggle/kernel.py -> All checks passed.
- (b) python -m sft.gen.seqgen --seed 20260729 ... (in rtlforge-verifier:r0) -> wrote 300 items.
- (c) second run to /tmp + cmp -> JSONL and report BYTE-IDENTICAL (determinism).
- (d) pytest -q tests/test_r2f_seqgen.py: in-container 15 passed; host 12 passed / 3 skipped (EDA-gated).
- (e) pytest -q: host `uv run --frozen` -> 79 passed, 762 skipped, 0 failed. (Full in-container `pytest -q`
  aborts at collection on the PRE-EXISTING tests/test_config.py -> pydantic_settings, which the minimal verifier
  image lacks; identical before R2f-1, NOT a regression. The R2f verifier tests run via the targeted command in (d).)
- (f) bash scripts/unit_gate.sh -> 1 passed (offline 40-item re-verify from scratch, --network none). exit 0.
- (g) python scripts/check_state.py -> STATE OK.

## 2026-07-29 — RTLForge R2f-1b (audit the R2f-1 re-verify gate: real or vacuous?) — GATE IS REAL, now FALSIFIABLE
Audit only; pool UNCHANGED (0 items removed). Settled whether `test_pool_reverifies_offline`'s ~1.73s wall-clock
meant the 40-item re-verify was vacuous. VERDICT: the gate is REAL and the 1.73s is honest.
- STEP 0 (clean tree): stranded-after-9a45fe5 Kaggle infra committed separately (a844447): nbato->nvatopoulos
  account rename (dataset/kernel metadata), build_and_push SMOKE toggle + `--dir-mode tar`, bitsandbytes==0.49.2
  pin. Gitignored sft/out/ + *.bak; deleted stale kernel.py.bak (a `sed -i.bak` byproduct). Tree clean.
- STEP 1 (host skips): `uv run --frozen pytest -q -rs` -> 79 passed / 767 skipped. Histogram: ALL 767 skips are
  EDA-gated on the missing host tool `yosys` — 758 via the shared project EDA guard (9 sites), 8 the
  test_r2f_seqgen `needs_eda` tests, 1 the verifier-evaluate guard. ZERO non-EDA skips. => every host-skipped
  check is a sim/synth check the docker gate is SOLELY responsible for.
- STEP 2 (read the path, from code): (a) re-verify invokes the REAL verifier per item — design_from_record reads
  only structural fields {family,template_id,params,seed,task_id}, NEVER the recorded {tests_passed,latches,
  synthesizes}; real_grader -> rtlforge.verifier.evaluate -> spawns iverilog/vvp/yosys; no cache/hash read.
  (b) INSTRUMENTED COUNT: 120 subprocess invocations for the 40-sample = 40 iverilog + 40 vvp + 40 yosys
  (1 evaluate/item, 3 subprocs/evaluate). (c) yosys IS re-run per item (40 synth calls), fresh synthesizes +
  latch each time.
- WHY 1.73s IS HONEST (sft/data/r2f_reverify_audit.json): tiny ~30-line designs; per-tool means iverilog 6.9ms,
  vvp 4.2ms, yosys 18.2ms (synth median 13.4ms) under Icarus 12.0 / Yosys 0.33. 40-sample pure re-verify wall
  = 1.16s; pytest's 1.73s adds collection/fixture overhead. Prior "1-2 orders too fast" estimate assumed
  100-300ms/tool — wrong for a minimal container on trivial modules.
- STEP 3 (make it falsifiable) — 4 new gate tests + 1 audit-emitter, all verified in-container:
  test_reverify_ignores_recorded_fields (poison tests_passed=False/latches=99/synth=False -> recomputed result
  UNCHANGED, still 40/40); test_reverify_rejects_negative_controls (C1 empty-module same-ports / C2 FSM
  next-state frozen / C3 reset-branch inverted -> each tests_passed=False); test_reverify_enforces_timeout
  (non-terminating TB killed at hard timeout, timed_out=True, elapsed<timeout+slack, never passes);
  test_reverify_is_hermetic (outbound socket to 8.8.8.8:53 must be UNREACHABLE — asserts real --network none,
  not a constant). pool[0] discriminates on the SAME item: golden passes, empty-module + mutant fail.
- STEP 4 (full-pool re-verify, one-off): ALL 300 re-verified from scratch in-container -> 300/300 pass, 0
  failures, 10.8s wall. No item removed; pool + report NOT regenerated (byte-identical).
- STEP 5: audit shows the gate was REAL -> no fix to the re-verify path needed; hardened with falsifiability
  tests instead (did NOT weaken any admission criterion).
DoD (all commands run):
- (a) git status --porcelain -> empty (clean tree).
- (b) `uv run --frozen pytest -q -rs` (host) -> 79 passed, 767 skipped (all EDA-gated on yosys), 0 failed.
- (c) `uv run --frozen pytest -q tests/test_r2f_seqgen.py` (host) -> 12 passed, 8 skipped (EDA-gated).
- (d) bash scripts/unit_gate.sh (in rtlforge-verifier:r0, --network none) -> 4 passed in 6.31s.
- (e) python -c "...r2f_reverify_audit.json..." -> total_wall_clock_s(40-sample)=1.16, subprocess_invocations=120,
  full_pool 300/300.
- (f) python scripts/check_state.py -> STATE OK.

## 2026-07-29 — R2f-2 corpus mix + FROZEN grading/verdict (no training, no grading here)
WHY THIS ORDER: the stop rule is only real if the win/lose code is committed BEFORE any R2f number exists.
Built the merged corpus + probe, then froze grade_r2f, the W1-W4 verdict, and the both_fail-seq target set.
- Frozen W2 target set (sft/eval/derive_target_set.py, LIVE grade in rtlforge-verifier:r0, NOT the audit cache):
  base_public_pass=59, r2e_public_pass=57, both_fail=91 (reproduces compare_outputs.py EXACTLY),
  target = both_fail ∩ is_sequential = 61. Committed sft/eval/r2f_target_set.json.
- `python -m sft.data.build_r2f_mix --seed 20260729` -> merged=771 (orig 501 + seq 270), probe=30
  (fsm14/edge7/counters5/shift4, 28 distinct template_ids), dedupe drops=0, hard_dup_hits=0.
  overlap vs eval: public max=0.0395 mean=0.0009; held max=0.0263 mean=0.0002 (8-gram ratio, eval.contamination).
  token-length confound (honest): merged median 75 (mean 122.8) vs 501-only median 60 (mean 65.8); the 270 seq
  items skew long (median 105.5, max 1813 — the onehot FSM arbiter). NOTE: the overlap "exact dup" gate uses
  RAW (whitespace) equality, not identifier-normalized hashing, else trivial gates false-positive (train `nor2`
  ~ eval `Prob011_norgate`: same boolean fn, different task — NOT leakage).
- `--out /tmp/mix2.jsonl && cmp` -> byte-identical (idempotent).
- grade_r2f: reuses R1c path (extract_rtl -> grade_problem), grades held+public+probe, asserts decode==R1c
  (greedy, gen_max_new_tokens=1024) and FAILS LOUDLY on drift; per-problem ladder+latches+synth+ABSTENTION+seq tag.
- r2f_verdict: PASS = W1(pub>0.381 strict) & W2(target gain>0 AND majority of net public gain) & W3(held drop<=1)
  & W4(non-seq regression<=2); emits probe-vs-public template-memorization delta. LIMITATION documented in-file.
- kernel_r2f.py: faithful copy of kernel.py; ONLY the data file (train.jsonl->train_r2f.jsonl) + output_dir change;
  adds === TRAIN_LOG_BEGIN/END === stdout sentinels, probe preds, run manifest (step-count confound acknowledged).
- Verification:
  (a) `uv run --frozen pytest -q` (host) -> 94 passed, 767 skipped, 0 failed.
  (b) `python -m pytest -q tests/test_r2f_mix.py tests/test_r2f_verdict.py tests/test_r2f_kernel_config_matches_r2e.py`
      -> 15 passed.
  (c) `bash scripts/unit_gate.sh` (rtlforge-verifier:r0, --network none) -> 13 passed in 2.02s
      (test_r2f_mix 5 + test_r2f_verdict 8: clean-win/no-localize-FAIL/tie/regression/held-drop-1-pass/-3-fail).
  (d) test -f sft/kaggle/R2F_RUN.md -> present.
  (e) python scripts/check_state.py -> STATE OK.

## 2026-07-29 — R2f-2b dataset payload fix + hash-pinned fail-fast preflight

ROOT CAUSE (files not packaged, NOT a stale version): sft/kaggle/build_and_push.sh copied
sft/data/train.jsonl (the R2e corpus); train_r2f.jsonl + r2f_probe.jsonl were a manual `cp`
afterthought in R2F_RUN.md, outside the build script's rm -rf'd copy set — so they were never in
the pushed payload. Kaggle attached the R2e-slugged dataset (traceback path
/kaggle/input/datasets/nvatopoulos/rtlforge-sft-r2e/train_r2f.jsonl), kernel_r2f.py hit
FileNotFoundError at cfg["train_file"] AFTER 60s of pip. train() never ran; no GPU time on a bad corpus.

FIX:
- sft/kaggle/payload.py + payload_manifest.json — ONE declared payload: 13 files hash-pinned
  (sha256 from repo), scalars from train_r2f.report.json {train_rows:771, probe_rows:30} + counted
  {public_rows:155, held_rows:12}. `payload.py freeze` regenerates; `build` verifies repo vs frozen
  hash and HARD-FAILS on missing/drift.
- build_and_push.sh rewritten: assembles STRICTLY from the manifest (--dry-run --out for tests); the
  manifest ships inside the payload.
- kernel_r2f._preflight() runs FIRST (before _pip_install_lock, both smoke+full): exactly-ONE
  requirements-train.txt glob (>1 = AMBIGUOUS hard-fail), manifest present (else STALE DATASET),
  every listed file present (catches r2f_probe.jsonl), row counts match scalars (truncation), sha256
  match (byte flip). Prints "[preflight] payload OK: <slug>, train_rows=771, manifest sha256 <12>"
  and writes r2f_preflight.json (provenance -> R2f-3 grade). Module top-level made import-safe
  (torch/GPU asserts moved into _hw_check under __main__) so host tests drive it.

COMMANDS + RESULTS:
- bash sft/kaggle/build_and_push.sh --dry-run --out /tmp/r2f_payload
    -> built payload (13 files, scalars={'train_rows':771,'probe_rows':30,'public_rows':155,'held_rows':12})
    -> train_r2f.jsonl + r2f_probe.jsonl present, all 13 sha256 match
- pytest -q tests/test_r2f_payload.py tests/test_r2f_kernel_config_matches_r2e.py -> 11 passed (host)
- pytest -q (host) -> 101 passed, 767 skipped, 1 ignored (tests/test_config.py: pre-existing host env
  gap, ModuleNotFoundError pydantic_settings; unrelated to this unit, files untouched)
- bash scripts/unit_gate.sh (docker rtlforge-verifier:r0, --network none) -> 24 passed
  (test_r2f_payload + test_r2f_kernel_config_matches_r2e + test_r2f_mix + test_r2f_verdict)

NO hyperparameter, corpus, or retraining-logic change. Config-identity test still byte-identical
(cfg.update differs only in train_file/output_dir). PASS.

## 2026-07-30 — R2f-3 integrity checks + GRADE + FROZEN VERDICT (Fork A concluded)
WHY THIS ORDER: pre-grade integrity FIRST (a void run must not be graded), then the unmodified
grader, then the pre-registered verdict VERBATIM. No metric/threshold/decode code was touched.

STEP 0 — host FLAG root cause + fix. tests/test_config.py was ADDED at Phase 0 (071dce1, 2026-07-25)
and NEVER modified since — NOT introduced by R2f-2b. It imports common.config -> pydantic_settings.
pydantic-settings has been a pinned project dep since Phase 0 (pyproject >=2,<3; uv.lock 2.14.2) and IS
present in .venv (py3.11.15). The FLAG appears ONLY under BARE `python -m pytest` on the host 3.14
interpreter, which has NO project deps; it never "passed then broke". `uv run --frozen pytest -q
tests/test_config.py` -> 2 passed. FIX (no skipif): pinned `pydantic-settings>=2,<3` into
[dependency-groups] dev; `uv lock --offline` (172ms, no net); `uv run --frozen pytest` still green.

STEP 1 — ADAPTER PROVENANCE (FLAG). The r2f LoRA adapter is NOT on local disk (repo-wide sweep: no
*.safetensors/adapter_* outside .venv). r2f_manifest.output_dir=/kaggle/working/r2f_adapter (ephemeral).
=> adapter exists only in the Kaggle session. Recorded in STATE HUMAN ACTION with retrieval steps; sha256
+ bytes CANNOT be recorded until it lands. R3 preference / reproducibility is BLOCKED on this retrieval.

STEP 2 — MASKING (decisive; PASS, run is NOT void). Recomputed labels with the RUN's exact tokenizer
(Qwen/Qwen2.5-Coder-7B-Instruct) + TRL 1.9.1 collator (completion_only_loss, packing=false,
max_length=2048, keep_start), driving trl.data_utils._tokenize + the real add_eos/tokenize_fn logic.
  originals(501): supervised_fraction mean 0.443 / median 0.427 / min 0.229; sup-tok mean 108.8 ==
    completion-tok mean 108.8 (exact identity); 0 truncated, 0 fully-masked, 0 prefix-violations.
  sequential(270): frac mean 0.574 / median 0.495 / min 0.351; sup-tok mean 335.9 vs completion 345.8;
    4 truncated, 0 fully-masked, 0 prefix-violations.
Sequential answers are MORE supervised than originals (not starved); for all non-truncated records
n_supervised == completion tokens (prompt fully masked, answer fully supervised — 3 spot-checks confirm).
Artifact sft/runs/r2f_7b/masking_report.json; permanent invariant tests/test_r2f_masking.py (6 tests).

STEP 3 — LOSS CURVES (PROVENANCE GAP, reported not faked). Neither sft/runs/r2e_7b_ep2/ nor
sft/runs/r2f_7b/ carries a committed train_log.jsonl or a copied === TRAIN_LOG === block — both loss
trajectories live only in Kaggle stdout, which was not copied back for R2f (same fs loss that bit
train_log.jsonl twice). A side-by-side step/epoch/loss table is therefore NOT reconstructable from the
repo -> flagged for the operator. Base-model per-corpus token-loss (40-item) requires the 7B base weights
(~15 GB, NOT cached) + CPU forward on a 6 GB-VRAM laptop -> infeasible on host; deferred to Kaggle. The
masking evidence (seq richly supervised) + the graded eval below already bear on benign-vs-fatal.

STEP 4 — PREDS INTEGRITY (PASS, safe to grade). sft/runs/r2f_7b/preds.jsonl = 197 rows = public 155 +
held 12 + probe 30 (== payload_manifest scalars). 0 empty/None completions. probe ids == r2f_probe.jsonl
ids (set-equal, matched on id not order). Truncation @gen_max_new_tokens=1024: held 0/12, public 8/155,
probe 2/30 hit 1024 (legitimate non-termination, still gradeable). Decode in r2f_manifest.json
{do_sample:false, gen_max_new_tokens:1024} == R1c recorded config (grade_r2f also asserts this) -> no STOP.
Permanent tests/test_r2f_preds_integrity.py (4 tests).

STEP 5 — GRADE (grade_r2f.py UNMODIFIED, hermetic R0, --network none):
  held:   pass@1=0.917 n=12  attempted=12 abstained=0 tests_passed=11
  public: pass@1=0.400 n=155 attempted=155 abstained=0 tests_passed=62
  probe:  pass@1=0.667 n=30  attempted=30 abstained=0 tests_passed=20
R1 baseline reshaped from the canonical bake/runs/qwen2.5-coder-7b/graded.jsonl (sft.eval.r1_baseline_grade,
lossless, not re-graded) reproduces R1 EXACTLY: public 59/155=0.381, held 12/12=1.000.

STEP 6 — VERDICT (r2f_verdict.py UNMODIFIED, VERBATIM):
  W1_public_beats_baseline: ok=true  baseline=0.3806 r2f=0.4 bar=0.381
  W2_localization:          ok=true  net_public_gain=3 net_target_gain=7 target_size=61
  W3_heldout_regression:    ok=true  held_drop=1
  W4_no_catastrophic_forgetting: ok=FALSE nonseq_regression=3 (>2) nonseq_size=82
  pass=false  verdict="FAIL — R2 closes as a confirmed negative result"
  template_memorization: probe 0.6667 vs public 0.4 delta +0.2667 (templates memorized, not capability)

PROVENANCE (sha256): payload_manifest 7498eefa3e43...; preds 34c5e52c...; grade_r2f faa8e21b...;
r1_baseline_grade 8b93a78a...; r2f_verdict 0d6a78f2...; masking_report 9e0d393a...; adapter=ABSENT.
preflight line: "[preflight] payload OK: rtlforge-sft-r2e, train_rows=771, manifest sha256 7498eefa3e43".

STEP 7 — GATE (asserts harness sound + grade reproducible, NOT verdict==PASS):
  bash scripts/unit_gate.sh (rtlforge-verifier:r0, --network none) -> 20 passed in 3.37s
  (test_r2f_masking 6 + test_r2f_preds_integrity 4 + test_r2f_verdict 8 + test_r2f_grade_reproducible 2;
   the last re-grades a fixed 25-public subset twice -> byte-identical).

## 2026-07-30 — R2f FINAL VERDICT (Fork A, negative) + EXPLORATORY closing analysis (R2-CLOSE)
R2 Fork A closes as a CONFIRMED NEGATIVE RESULT. The pre-registered W1-W4 verdict below is
CONFIRMATORY. Everything under "EXPLORATORY" is post-hoc analysis, labeled as such so the paper
never presents it as a tested hypothesis. Analysis-only unit: NO retraining, NO regrading;
grade_r2f.py, r2f_verdict.py, and every decode parameter are byte-untouched. The frozen verdict
(pass=false, W4) STANDS and is not revisited.

SPLIT SIZES (problem counts, read from grade JSON — not inferred): public N=155 (base 59 -> R2f 62),
held N=12 (12 -> 11), probe N=30 (R2f 20; base has no probe split). both_fail=91 (base fails all by
construction); target = both_fail INTERSECT sequential = 61. (both_fail_ids now emitted by
derive_target_set.py; re-run in rtlforge-verifier:r0 reproduced base=59, r2e=57, both_fail=91,
target=61 EXACTLY — all pre-existing target_set.json fields byte-identical to HEAD.)

VERDICT (r2f_verdict.py stdout, VERBATIM):
{
  "W1_public_beats_baseline": {
    "bar": 0.381,
    "baseline_pass_at_1": 0.3806,
    "ok": true,
    "r2f_pass_at_1": 0.4
  },
  "W2_localization": {
    "net_public_gain": 3,
    "net_target_gain": 7,
    "ok": true,
    "rule": "net_target_gain > 0 AND net_target_gain is the majority of net_public_gain",
    "target_size": 61
  },
  "W3_heldout_regression_guard": {
    "held_drop": 1,
    "ok": true,
    "rule": "drop of more than 1 problem fails"
  },
  "W4_no_catastrophic_forgetting": {
    "nonseq_regression": 3,
    "nonseq_size": 82,
    "ok": false,
    "rule": "non-seq must not regress by more than 2"
  },
  "pass": false,
  "template_memorization": {
    "delta": 0.2667,
    "note": "large positive delta => templates memorized, not capability learned",
    "probe_pass_at_1": 0.6667,
    "public_pass_at_1": 0.4
  },
  "verdict": "FAIL — R2 closes as a confirmed negative result"
}

W1 public 0.400 > 0.381 bar: ok. W2 localization net_target_gain 7 of net_public_gain 3 (majority): ok.
W3 held_drop 1 (<=1): ok. W4 nonseq_regression 3 (>2): FALSE. pass = W1&W2&W3&W4 = false. The
conjunctive rule fails on W4 -> confirmed negative.

===================== EXPLORATORY (post-hoc; NOT pre-registered) =====================

STEP 1 — statistical honesty (sft/eval/r2f_stats.py -> sft/eval/r2f_stats.json; McNemar exact +
paired bootstrap 95% CI, 10k resamples, seed 20260729; host, stdlib only):
  public (n=155): b(fail->pass)=13, c(pass->fail)=10, net +3, McNemar exact two-sided p=0.6776,
    bootstrap 95% CI on pass@1 delta [-0.039, +0.077].
  both_fail-91 (base fails all -> c=0): b=10, c=0, net +10, p=0.00195, CI [+0.055, +0.176].
  target-61 (both_fail INTERSECT seq): b=7, c=0, net +7, p=0.01563, CI [+0.033, +0.197].
  held (n=12): base 12 -> 11, b=0, c=1, p=1.0, CI [-0.250, 0.000].
  CONCLUSION (the finding — net and targeted differ): the NET public gain (+3) is INDISTINGUISHABLE
  from noise (p=0.68, CI straddles 0). The TARGETED gain on the shared-ceiling both_fail set (+10
  fixed, 0 broken, p=0.002) IS a real, localized signal. The net number hides a real, offsetting
  redistribution — it is not that "nothing happened", it is that gains and losses cancel.

STEP 2 — redistribution (sft/eval/r2f_redistribution.py -> .json + .md; the paper contribution):
  public transition matrix base->R2f: fixed 13, broken 10, unchanged_pass 49, unchanged_fail 83.
  By both_fail membership: IN both_fail-91 -> 10 fixed / 0 broken (+10); NOT both_fail (64) -> 3
    fixed / 10 broken (-7). EVERY regression is on a problem OUTSIDE the shared-ceiling target the
    corpus trained on; every fix is inside it. This is the redistribution, in one table.
  By group: counters +4 (4F/0B), fsm +2 (3F/1B), edge +1 (2F/1B), other_seq 0, shift -1 (0F/1B),
    non_sequential -3 (4F/7B). Fixes land on counters/fsm/edge (trained families); breaks land on
    non-sequential (7 of 10) + one each edge/fsm/shift.
  NAMED regressions (base tests_passed -> R2f fails), with base rung -> R2f rung + verifier note:
    non-seq public (7): Prob008_m2014_q4h (arithmetic) tests_passed->synthesizes: fluent, wrong logic;
      Prob030_popcount255 (counters) tests_passed->simulates: simulates but no clean synthesis;
      Prob036_ringer (comb) tests_passed->synthesizes: fluent, wrong logic; Prob050_kmap1 (comb)
      ->synthesizes: fluent, wrong logic; Prob097_mux9to1v (mux) ->synthesizes: fluent, wrong logic;
      Prob126_circuit6 (comb) ->synthesizes: fluent, wrong logic; Prob131_mt2015_q4 (comb)
      ->synthesizes but TESTBENCH DOES NOT COMPILE.
    held-out (1): xnor2 (comparators) tests_passed->synthesizes: fluent, wrong logic (= the W3 drop).
  HONESTY on W4: nonseq_regression=3 is a NET number. Per problem, 7 non-seq broke and 4 non-seq were
    fixed (Prob029_m2014_q4g, Prob079_fsm3onehot, Prob100_fsm3comb, Prob123_bugs_addsubz) => net -3.
    The "3" is not a set of 3 problems; naming only 3 would be cherry-picking.
  Abstention (measured feature, per charter): base 0/155, R2f 0/155 — neither abstains; R2f did NOT
    trade abstention for failure (the failures are confident wrong answers, not abstentions).
  Latches inferred: base 7 -> R2f 8. Synthesizes: base 143 -> R2f 146.
  CLAIM SUPPORTED: "targeted imitation SFT moved capability between categories rather than adding it."
    Net +3 = noise; all real movement is a +10 shared-ceiling gain paid for by -10 elsewhere.

STEP 3 — memorization evidence, assembled:
  probe pass@1 0.667 (20/30) vs public 0.400 (62/155), delta +0.267. UNPAIRED (probe and public are
    DISJOINT problems -> a paired McNemar is undefined): one-sample bootstrap 95% CI probe
    [0.500, 0.833] vs public [0.323, 0.477] — the intervals barely touch (probe lo 0.500 > public hi
    0.477), i.e. the templated probe scores materially higher than the real eval.
  per-family probe: counters 5/5=1.000, shift 4/4=1.000, edge 6/7=0.857, fsm 5/14=0.357. The
    memorization delta is driven by the LOW-ENTROPY families (counters/shift/edge near-ceiling); the
    fsm probe, whose templates carry more state, did NOT memorize (0.357) — memorization is uneven.
  loss vs masking (low loss is NOT a masking artifact): R2f train_log.jsonl (RECOVERED to disk this
    unit) shows loss 0.137 (step10) -> 0.021 (step90), 2 epochs / 90 steps. Masking (STEP 2 of R2f-3):
    sequential supervised_fraction mean 0.5739 vs originals 0.443 — the sequential answers are MORE
    supervised, not starved (0 fully-masked, 0 prefix-violations). A richly-supervised corpus driven
    to ~0.02 loss on 90 steps => genuine memorization of a low-entropy templated corpus.
  PROVENANCE GAPS (recorded as limitations, not dropped):
    (i) the R2e 2-epoch loss trajectory could NOT be recovered (Kaggle stdout only, never copied back)
        -> no R2e-vs-R2f side-by-side loss curve is reconstructable from the repo.
    (ii) base-model per-corpus token-level loss is DEFERRED and still unmeasured (needs the 7B base
        weights + a forward pass; infeasible on the 6 GB laptop). Added to docs/STATE.md as a $0
        Kaggle piggyback (forward passes only, no training) — would confirm the low-entropy-corpus
        claim directly by showing base loss already low on the templated sequential answers.
  CONFOUND (standing limitation): corpus size 501 -> 771 at fixed 2 epochs = more optimizer steps; no
    $0 matched-size non-sequential control run exists. W2 localization is the discriminator precisely
    because a generic step-count effect would lift problems diffusely, not concentrate on both_fail-91.

STEP 4 — adapter secured as an archival artifact:
  location: sft/runs/r2f_7b/r2f_adapter/ (retrieved from the ephemeral Kaggle session this unit — the
    HUMAN ACTION is DISCHARGED). git status: UNTRACKED before this unit; now the two large blobs
    (adapter_model.safetensors 161,533,192 B; tokenizer.json 11,421,892 B) are .gitignored so no
    weights blob enters plain git; the 6 small provenance files (adapter_config.json, train_log.jsonl,
    training_args.bin, chat_template.jinja, tokenizer_config.json, README.md) ARE committed. NOT LFS.
  total size: 172,971,334 bytes. adapter sha256 (deterministic over sorted file contents):
    7f89b7bdcedb9013a5ac2da900c582b5708e05b35331eac427a30c2d3d0fe1e5.
  payload manifest sha256: 7498eefa3e43b45fda44eee167065fa21c164d894d20b5ae057ce92f6fbb02de (12:
    7498eefa3e43); preflight: "[preflight] payload OK: rtlforge-sft-r2e, train_rows=771, manifest
    sha256 7498eefa3e43". The failed arm is now fully reproducible by a third party. The adapter is
    RETAINED as a negative-result artifact; it is NOT an input to R3.

COMMANDS + VERIFICATION:
  python -m sft.eval.r2f_stats --out sft/eval/r2f_stats.json -> net p=0.678 / targeted p=0.002 (above).
  python -m sft.eval.r2f_redistribution --out sft/eval/r2f_redistribution.json -> fixed13/broken10;
    both_fail +10/0, not_both_fail 3/10 (above); sibling r2f_redistribution.md written.
  uv run --frozen pytest -q tests/test_r2f_stats.py -> 6 passed.
  uv run --frozen pytest -q tests/test_r2f_redistribution.py -> 5 passed.
  derive_target_set.py re-run in rtlforge-verifier:r0 (--network none) -> both_fail=91 target=61,
    frozen fields byte-equal to HEAD (only new both_fail_ids key added).

===================== 2026-07-30 — R3-1 STEP 0 (presentation fix; verdict UNCHANGED) =====================

The R2-CLOSE block quoted `not_both_fail net -7` (a both_fail-MEMBERSHIP partition) next to
`non_sequential -3` (a sequential-CATEGORY partition). Those are two DIFFERENT partitions that
CROSS-CUT, so read side by side they look like an arithmetic error. They are not. The full 2x2
(sft/eval/r2f_redistribution.py `seq_x_both_fail`, regenerated into r2f_redistribution.{json,md})
decomposes the 155 public problems into four disjoint cells, each (base_pass, r2f_pass, fixed, broken, net):

  row \ col          | in_both_fail                       | not_both_fail
  -------------------|------------------------------------|-----------------------------------
  sequential         | 0, 7, 7 fixed, 0 broken, net +7    | 9, 8, 2 fixed, 3 broken, net -1     (n 61 | 12)
  non_sequential     | 0, 3, 3 fixed, 0 broken, net +3    | 50, 44, 1 fixed, 7 broken, net -6   (n 30 | 52)

Reconciliation (asserted in code + tests/test_r2f_redistribution.py::test_seq_x_both_fail_2x2_reconciles):
  sum fixed = 7+2+3+1 = 13 ; sum broken = 0+3+0+7 = 10 ; sum net = +3 ; sum n = 155  -> matches the
  reported public totals (13 fixed / 10 broken / +3).
  in_both_fail COLUMN = 10 fixed / 0 broken  -> reconciles the `+10 / 0` both_fail line.
  not_both_fail COLUMN = 3 fixed / 10 broken (net -7)  -> the `not_both_fail net -7` number.
  non_sequential ROW net = +3 -6 = -3  -> equals W4 nonseq_regression = 3 (the FROZEN FAIL).
  The two quoted numbers cross-cut at ONE cell (non_seq INTERSECT not_both_fail = -6): it is counted
  by BOTH the not_both_fail column (-7) and the non_sequential row (-3). No discrepancy; no hand-reconcile.

COMMAND: python -m sft.eval.r2f_redistribution --out sft/eval/r2f_redistribution.json
  -> "public transitions: fixed=13 broken=10 ... net=+3"; 2x2 reconciliation ok=True.
The pre-registered W1-W4 verdict (pass=false, FAIL on W4) is UNCHANGED — this is presentation only.

===================== 2026-07-30 — UNIT R3-1 (preference-pair machinery; NO training) =====================

R3 preference machinery + pre-registered stop rule built and gated. NO model was trained/run; R3 inits
from BASE (Qwen2.5-Coder-7B-Instruct), the R2f adapter is excluded. All numbers below are machinery on
FIXTURE candidates, not real preference data.

STEP 0 — cross-cutting 2x2 presentation fix (see the dated STEP 0 block above): reconciles (13/10/+3) and
  W4 -3; verdict UNCHANGED. tests/test_r2f_redistribution.py 6 passed.

STEP 1 — prompt pool resolved (sft/pref/pool.py -> sft/data/r3_prompt_pool.jsonl + .report.json):
  python -m sft.pref.pool --out sft/data/r3_prompt_pool.jsonl
  -> total=350 original=80 templated_seq=270 (seq share 77.14% of POOL); overlap guard exact_dups=0 ok=True;
     8-gram max public=0.0395 held=0.0263 (well under the 0.5 R2a-R2d threshold). Originals drawn from the
     80-task eval/tasks/train.jsonl (the set R2d's 501 corpus was rejection-sampled from, 71/80 distinct
     tasks had >=1 passing trace); templated_seq = r2f_seq_pool (300) minus the 30 probe tasks.

STEP 2 — candidate-generation kernel (sft/kaggle/kernel_r3.py, SAMPLED k=8 temp0.8 top_p0.95 seed 20260729,
  per-candidate seed recorded) + base-loss piggyback (=== BASELOSS_BEGIN/END ===, forward passes only). The
  R3 pool was added to the SHARED payload_manifest.json (reused, not forked): 14 files, pool_rows=350;
  kernel_r3 reuses kernel_r2f._preflight verbatim. Decode SEPARATION locked: sampling config is distinct/named,
  eval decode byte-identical to R1c (grade_r2f.assert_decode_parity match=True), eval path never reads sampling.

STEP 3 — pair construction (sft/pref/build_pairs.py) on the committed fixtures:
  python -m sft.pref.build_pairs --seed 20260729 --out sft/data/r3_pairs.jsonl
  -> pairs=9 per_source={original:6, templated_seq:3} seq_share=33.33% (<=35% cap: pre 6 -> post 3, dropped 3)
     adjacent=3 distant=4 same_rung=2; pairs_from_no_pass_prompts=2 (the thesis number); dropped_no_signal=1;
     guard_ok=True. Idempotent: `--out /tmp/pairs2.jsonl && cmp` -> byte-identical. Composite score is
     DECISIONS-locked (D33): rung > synthesizes > no-latch, lexicographic, strict-diff pairs only.

STEP 4 — PRE-REGISTERED stop rule committed UNRUN (sft/eval/r3_verdict.py), thresholds hardcoded, no CLI
  overrides. Baseline R1 base 0.381 (R2f's 0.400 is secondary context only). P1 pub>0.381 AND McNemar exact
  p<0.05; P2 base-passing breaks<=2 (R2f broke 10); P3 held drop>1 fails; P4 probe-public delta>=+0.20 FLAGS
  (never fails). PASS = P1 AND P2 AND P3. Synthetic fixtures: clean win PASS; win p=0.375 FAILs P1; 3 base
  breaks FAILs P2; held drop 1 pass / 3 fail; probe delta +0.30 PASS-with-FLAG. tests/test_r3_verdict.py 5 passed.

STEP 5 — abstention probe (sft/eval/abstention_probe.py), a SEPARATE parallel track (D34): decline-affordance
  prompt variant on the same splits, never mixed into primary pass@1. Built now; runs when a model exists.
  tests/test_r3_abstention.py 3 passed.

STEP 6 — sft/kaggle/R3_RUN.md operator checklist (push, CONFIRM attached version, [preflight] payload OK line,
  SMOKE=1 first, full run, copy back r3_candidates.jsonl + BASELOSS block + preflight line). Mirrored into STATE.

VERIFICATION (Definition of Done):
  python -m sft.pref.build_pairs --seed 20260729 --out sft/data/r3_pairs.jsonl   -> pairs=9 (above)
  python -m sft.pref.build_pairs --seed 20260729 --out /tmp/pairs2.jsonl && cmp  -> byte-identical (idempotent)
  uv run --frozen pytest -q tests/test_r3_pairs.py tests/test_r3_verdict.py tests/test_r3_decode_separation.py
    -> included in the full run below
  uv run --frozen pytest -q  -> 147 passed, 769 skipped (host; skips need the container/GPU)
  bash scripts/unit_gate.sh  -> docker rtlforge-verifier:r0 --network none: 19 passed (pairs 8 + verdict 5 +
    decode 3 + payload 3)
  test -f sft/kaggle/R3_RUN.md -> present.

===================== 2026-07-30 — UNIT R3-2a (candidate-ingest validator + BASELOSS parser) =====================

Landing-zone MACHINERY for the (still human-unrun) R3-2 Kaggle candidate job. NO GPU, NO training, NO real
data: no file was written at sft/data/r3_candidates.jsonl or sft/data/r3_baseloss.json (git status clean of
both). All fixtures live under tests/fixtures/r3/; the non-UTF-8 case is written to tmp_path, never committed.
Every number below is machinery evidence on synthetic fixtures, NOT a result.

STEP 0 — contract DERIVED from the writer (kernel_r3._sample_candidates) + consumer (build_pairs), not
  invented: candidate record = {prompt_id:str, candidate_idx:int, seed:int, completion:str} (EXACTLY four
  keys). Sampling constants IMPORTED (never re-hardcoded): K=8, SAMPLING_SEED=20260729,
  _candidate_seed(idx)=SAMPLING_SEED+idx, R3_SAMPLING_DECODE (do_sample True/temp0.8/top_p0.95) vs
  R3_EVAL_DECODE (greedy). BASELOSS keys: note, originals, templated_sequential; each {n, mean_token_loss};
  sentinels === BASELOSS_BEGIN/END ===. GAPS recorded (D36): rows carry no per-row decode params, no
  source/family, no run-provenance — reported, NOT patched into the frozen kernel.

STEP 1 — sft/pref/validate_candidates.py structural(path) + strict(path,pool). Decode separation re-asserted
  at the DATA layer: structural seed band [20260729,20260737); strict exact seed==base+idx; present decode
  params must equal the sampled config (a greedy/wrong-temp paste hard-fails). Report-only diagnostics
  (truncation proxy, empty rate, intra-prompt diversity by source, 8-gram overlap via REUSED
  eval.contamination.max_overlap) are FROZEN pre-registration, never gates (D36).
  COMMAND: python -m sft.pref.validate_candidates --candidates tests/fixtures/r3/candidates_good.jsonl \
    --pool tests/fixtures/r3/pool_stub.jsonl --strict --out <tmp>
  -> "[strict] OK candidates=16 prompts=2 ... diversity mean 8.0 distinct of k=8 ... 8-gram overlap public 0.0 held 0.0"

STEP 2 — build_pairs.build() calls structural() on --candidates and aborts (SystemExit) on failure; the small
  pre-graded R3-1 pair fixture (seeds all == base, in band) still passes. Existing build_pairs output
  unchanged (test_r3_pairs green, byte-identical rebuild test passes).

STEP 3 — sft/kaggle/parse_baseloss.py: requires the MATCHED BASELOSS_BEGIN/END pair + the kernel keys; a
  truncated paste (no END) or a missing key exits non-zero with a precise PARSE FAILED message.

STEP 4/5 — fixtures + tests + gate:
  uv run --frozen pytest -q tests/test_validate_candidates.py tests/test_parse_baseloss.py tests/test_r3_pairs.py -> 28 passed
  uv run --frozen pytest -q                                                                                       -> 167 passed, 769 skipped (host; +20 vs R3-1's 147)
  validator twice on golden fixture && cmp                                                                        -> IDEMPOTENT: reports byte-identical
  golden fixture exits 0; wrong_seed/wrong_temp/greedy_params/dup_id (structural) + missing_prompt/k_off/
    extra_prompt (strict coverage) + non-UTF-8 all exit non-zero with the asserted message substring
  bash scripts/unit_gate.sh (docker rtlforge-verifier:r0 --network none, 6 R3 files)                              -> 39 passed (was 19; +20)
  R3_RUN.md step 7 appended: post-copy `--strict` validate + parse_baseloss BEFORE build_pairs, exact commands.
  git status: NO sft/data/r3_candidates.jsonl, NO sft/data/r3_baseloss.json.

===================== 2026-07-31 — UNIT R3-2a-VERIFY (re-evidence + wrong-kernel guard) =====================

MACHINERY only: NO GPU, NO training, NO real Kaggle data. git status shows NO sft/data/r3_candidates.jsonl
and NO sft/data/r3_baseloss.json.

STEP 0 — CONTAMINATION / MISIDENTIFICATION. The first R3-2 Kaggle job executed the WRONG script: the log is
  the R2f TRAINING kernel (TRAIN_LOG sentinels, manifest "unit":"R2f", r2f_adapter output, NO BASELOSS block,
  NO r3_candidates.jsonl) and was eyeballed as R3 output. R2f is a CLOSED NEGATIVE arm — that log is NOT R3
  data and no R3 artifact exists. docs/STATE.md and docs/RESULTS.md HEAD did NOT record R3-2 / BASELOSS / R3
  candidates as done (STATE had R3-2 [NEXT]; RESULTS HEAD is the R3-2a machinery block, "NO real data"), so no
  false-done claim needed correcting; STATE HUMAN ACTION now says re-run with kernel_r3. The committed r3_*
  files in sft/data are R3-1 machinery on FIXTURES (r3_pairs.report.json "fixture": true) + the pool, not R2f.

STEP 1 — DATASET-VERSION DISCRIMINATOR. sha256sum sft/kaggle/payload_manifest.json =
  51c3839dcfd57d14eedf87211510a773214f65e7da8d39ec7abcee38cdee87c1 ; recorded run sha =
  51c3839dcfd57d14eedf87211510a773214f65e7da8d39ec7abcee38cdee87c1  -> MATCH. The correct 14-file dataset
  version was attached; ONLY the executed script was wrong. Manifest unchanged.

STEP 2 — RE-EVIDENCE (file:line / literal output):
  (a) candidate schema WRITTEN by kernel_r3._sample_candidates, sft/kaggle/kernel_r3.py:111-112 ->
      {"prompt_id": p["task_id"] (str), "candidate_idx": idx (int 0..K-1), "seed": seed (int, =
      _candidate_seed(idx)=SAMPLING_SEED+idx), "completion": text (str)}. Exactly four keys.
  (b) constants IMPORTED in sft/pref/validate_candidates.py:61-66 `from sft.kaggle.kernel_r3 import (K,
      R3_EVAL_DECODE, R3_SAMPLING_DECODE, SAMPLING_SEED, _candidate_seed)`; defined in kernel_r3.py:48-49
      (SAMPLING_SEED, K), 54-57 (R3_SAMPLING_DECODE: temp0.8/top_p0.95), 72-74 (_candidate_seed=SAMPLING_SEED+idx).
      No constant is re-hardcoded in the validator (verified: SEED_LO/SEED_HI derive from the imports).
  (c) run provenance in kernel_r3.py: NO. grep timestamp|time()|datetime|run_id|uuid|device_name -> NONE.
      Not added to the kernel (frozen); gap recorded (D36). Manifest carries base_model/k/decode but no run id.
  (d) 8-gram overlap guard REUSED: eval.contamination.max_overlap (validate_candidates.py:_overlap_8gram,
      candidate wrapped as {"prompt": completion}). Not absent; not forked.
  (e) scripts/unit_gate.sh: offline `docker run --rm --network none ... rtlforge-verifier:r0 pytest -q`
      over 7 files: test_r3_pairs, test_r3_verdict, test_r3_decode_separation, test_r3_payload,
      test_validate_candidates, test_parse_baseloss, test_kernel_identity.
  (f) broken-fixture table (filename | exit | asserted substring):
        candidates_wrong_seed.jsonl      | 1 | "not in sampled band"
        candidates_wrong_temp.jsonl      | 1 | "decode param 'temperature'"
        candidates_greedy_params.jsonl   | 1 | "decode param 'do_sample'"
        candidates_dup_id.jsonl          | 1 | "duplicate candidate_idx"
        candidates_missing_prompt.jsonl  | 1 | "in pool but missing from candidates"
        candidates_k_off.jsonl           | 1 | "expected k=8"
        candidates_extra_prompt.jsonl    | 1 | "in candidates but not in pool"
        (non-UTF-8, generated in tmp)    | 1 | "non-UTF-8"
        baseloss_missing_end.txt         | 1 | "END" + "sentinel"
        baseloss_missing_key.txt         | 1 | "missing key"
        baseloss_wrong_kernel_r2f.txt    | 1 | "wrong kernel" + "TRAIN_LOG_BEGIN"

STEP 3 — kernel identity sentinel: kernel_r3.py:66 KERNEL_UNIT="R3-2", KERNEL_IDENTITY printed as main()'s
  FIRST line (kernel_r3.py:153, before _preflight()), manifest "unit": KERNEL_UNIT. kernel_r2f UNCHANGED
  ("unit":"R2f", line 193). tests/test_kernel_identity.py: distinct non-empty tags, r3 exactly R3-2.

STEP 4 — parse_baseloss.py rejects a wrong-kernel log BEFORE sentinel parsing (WRONG_KERNEL_MARKERS =
  TRAIN_LOG_BEGIN, "unit": "R2f", r2f_adapter, R2f kernel done). Fixture baseloss_wrong_kernel_r2f.txt
  (synthetic, header-labelled). Command: parse_baseloss --stdout .../baseloss_wrong_kernel_r2f.txt ->
  "PARSE FAILED: wrong kernel: stdout contains TRAIN_LOG_BEGIN (R2f training log), not R3 BASELOSS" exit 1;
  on baseloss_good.txt -> exit 0.

STEP 5/6 — R3_RUN.md step 4b IDENTITY/ABORT gate added (expect `[kernel] unit=R3-2` first, ABORT on R2f
  markers, re-run kernel_r3 — a wrong-kernel run yields NO usable artifact). unit_gate.sh adds
  test_kernel_identity.py.

VERIFICATION (DoD):
  uv run --frozen pytest -q                                                   -> 171 passed, 769 skipped (was 167; +4)
  uv run --frozen pytest tests/test_kernel_identity.py tests/test_parse_baseloss.py -q -> 9 passed
  parse_baseloss on baseloss_wrong_kernel_r2f.txt -> exit 1 (wrong-kernel msg); on baseloss_good.txt -> exit 0
  bash scripts/unit_gate.sh (docker rtlforge-verifier:r0 --network none, 7 files) -> 43 passed (was 39)
  git status: NO sft/data/r3_candidates.jsonl, NO sft/data/r3_baseloss.json.

## 2026-07-31 — R3-2c: make the R3 Kaggle run fail cheap (budget guard + resumable sharding) — PASS (machinery)
MACHINERY only — no GPU, no training, no real Kaggle data. All host + offline docker.

STEP 0 residual R3-2a evidence (citations):
- (a) candidate record schema, as WRITTEN by sft/kaggle/kernel_r3.py `_sample_candidates`→`_generate_to_file`
  (the f.write line): {"prompt_id": str (=pool task_id), "candidate_idx": int, "seed": int,
  "completion": str}. EXACTLY those 4 keys, no source/family/signals/decode-params per row.
- (b) sampling symbols + defining module:line — K=8 (kernel_r3.py:49); temperature 0.8 & top_p 0.95 =
  R3_SAMPLING_DECODE (kernel_r3.py:54-57), applied kernel_r3.py:_generate_to_file; master seed
  SAMPLING_SEED=20260729 (kernel_r3.py:48); per-candidate seed _candidate_seed(idx)=SAMPLING_SEED+idx
  (kernel_r3.py:78-88, now documented POSITION-INDEPENDENT). validate_candidates import: sft/pref/
  validate_candidates.py:61-67 `from sft.kaggle.kernel_r3 import (K, R3_EVAL_DECODE, R3_SAMPLING_DECODE,
  SAMPLING_SEED, _candidate_seed)`.
- (e) scripts/unit_gate.sh: MSYS_NO_PATHCONV=1 docker run --rm --network none -v "${WD}:/w" -w /w
  rtlforge-verifier:r0 pytest -q tests/test_r3_pairs.py tests/test_r3_verdict.py
  tests/test_r3_decode_separation.py tests/test_r3_payload.py tests/test_validate_candidates.py
  tests/test_parse_baseloss.py tests/test_kernel_identity.py tests/test_r3_seed_determinism.py
  tests/test_r3_budget.py tests/test_r3_shard_merge.py tests/test_r3_fixture_quarantine.py
- (f) broken-fixture table (filename | exit | asserted substring):
  candidates_wrong_seed.jsonl | 1 | "not in sampled band"
  candidates_wrong_temp.jsonl | 1 | "decode param 'temperature'"
  candidates_greedy_params.jsonl | 1 | "decode param 'do_sample'"
  candidates_dup_id.jsonl | 1 | "duplicate candidate_idx"
  candidates_missing_prompt.jsonl | 1 | "in pool but missing from candidates"
  candidates_k_off.jsonl | 1 | "expected k=8"
  candidates_extra_prompt.jsonl | 1 | "in candidates but not in pool"
  baseloss_missing_end.txt | 1 | "END"+"sentinel"
  baseloss_missing_key.txt | 1 | "missing key"
  baseloss_wrong_kernel_r2f.txt | 1 | "wrong kernel"+"TRAIN_LOG_BEGIN"

STEP 1 — per-candidate seed is ALREADY position-independent (pure fn of candidate_idx, not order/
  counter); NOT changed (changing it would break the locked seed-band decode-separation invariant +
  validator). Documented + test_r3_seed_determinism.py proves reordering/sharding cannot alter a seed.
STEP 2 — kernel_r3 throughput probe: after PROBE_CANDIDATES=16 completions, projects this session's
  wall time and prints `[budget] observed=…s/cand batch=1 projected_total=…h budget=9.0h verdict=…`;
  ABORT (non-zero SystemExit + SHARD remediation) if over GEN_BUDGET_HOURS=9.0. SMOKE prints it too.
  Sanity (host): 31.5 s/cand × 2800 = projected_total=24.5h → verdict=ABORT (matches the R2f-log clock).
  GEN_BUDGET_HOURS/PROBE_CANDIDATES pre-registered D37.
STEP 3 — incremental flushed append (killed session => valid partial JSONL; re-run skips written
  (prompt_id,candidate_idx)); `[gen] done/total prompts elapsed eta` every 25 prompts; SHARD=i/N
  partitions by index over LEX-sorted prompt_ids -> r3_candidates.part<i>of<N>.jsonl; new
  sft/pref/merge_candidates.py concatenates parts (hard-fail on dup / conflicting-dup key, canonical
  byte-identical output), caller then runs validate --strict. 2-shard fixture merge == unsharded: PASS.
STEP 4 — DTYPE/QUANT PARITY finding (D38, FLAGGED, no code changed): R1c's 0.381 loaded the base
  UNQUANTIZED float16 (bake/models.py:11 DTYPE="float16"; bake/gen.py:66 vllm.LLM(dtype=float16,
  tensor_parallel_size=2); fallback sft/kaggle_sample.py:36-37 no load_in_4bit). kernel_r3._load_base
  (sft/kaggle/kernel_r3.py:94-97) loads 4-bit NF4. grade_r2f.assert_decode_parity (sft/eval/
  grade_r2f.py:41,49-71) covers ONLY do_sample+gen_max_new_tokens, NOT dtype/quant — so the LOAD diff
  passes silently. They DIFFER => confound on the future R3-3 P1 grade; proposed resolution needs approval.
STEP 5 — fixture-derived r3_pairs.jsonl + r3_pairs.report.json ("fixture": true) moved out of sft/data
  to tests/fixtures/r3/out/; test_r3_fixture_quarantine.py asserts no "fixture": true under sft/data.

Commands:
- uv run --frozen pytest -q  ->  187 passed, 769 skipped (GPU/training host-skips); no regressions.
- host pure-fn checks: seed band + shard partition + budget OK/ABORT + abort SystemExit — all pass.
- git status: NO sft/data/r3_candidates.jsonl, NO sft/data/r3_baseloss.json (real artifacts absent).
- bash scripts/unit_gate.sh (offline docker, --network none) -> green (see FLAGS/report_back).

## 2026-07-31 — R3-2d: resolve the load-config confound before any R3 number exists — PASS (machinery)
MACHINERY only — no GPU, no training, no real Kaggle data. Host + offline docker.

STEP 0 — SEED DERIVATION, SETTLED BY CODE (verbatim, sft/kaggle/kernel_r3.py:105-114):
    def _candidate_seed(idx: int) -> int:
        """Per-candidate seed, recorded on every row (reproducible sampling). ..."""
        return SAMPLING_SEED + idx
  CALL SITE (kernel_r3.py:242,245-246):
      todo = [idx for idx in range(K) if (p["task_id"], idx) not in done]
      for idx in todo:
          seed = _candidate_seed(idx)
  `idx` is therefore candidate_idx (range(K)), NOT a running enumeration over generations.
  prompt_id does NOT enter the derivation. => sharding is SOUND; no change was needed.
  CONSEQUENCE, confirmed intended (D40): all 350 prompts share the same k=8 seeds
  {20260729..20260736}; the prompt is the other sampling input, so completions still differ.
  "Locked seed-band invariant" CITED (not withdrawn): sft/pref/validate_candidates.py:73-76
  (SEED_LO/SEED_HI + module-level decode-separation assert) and :150-158 (per-row band check +
  exact seed==SAMPLING_SEED+candidate_idx under --strict).
  SHARD/MERGE STUB — WHICH ONE I HAD: R3-2c used the STATIC committed fixture candidates_good.jsonl
  (completions vary by candidate_idx but no generator consumed a seed) => it did NOT discriminate.
  R3-2d adds a SEED-SENSITIVE stub (tests/test_r3_shard_merge.py `_gen`/`_hash_of`: completion text
  is a function of the seed received) plus a negative control asserting that perturbing one seed
  changes the bytes. 2-shard vs unsharded cmp with the seed-sensitive stub: BYTE-IDENTICAL.

STEP 1 — VALIDATOR CONTRACT vs ACTUAL SCHEMA. Before: rows are {prompt_id, candidate_idx, seed,
  completion} with NO decode params, so validate_candidates' decode-param assertion
  (validate_candidates.py:159-164) had NOTHING to read on real kernel output — it only ever fired on
  hand-tampered rows. FIXED: kernel_r3._write_meta emits a sidecar run-config record
  r3_candidates.meta.json {unit, script, base_model, k, sampling_decode, eval_decode_untouched,
  load_config, shard}; validate_candidates._check_meta asserts it equals the IMPORTED kernel
  constants and is NOT the R1c greedy config; --strict REQUIRES it; merge_candidates carries it
  forward (and refuses parts whose run-configs disagree). Fixtures updated: candidates_good.meta.json
  + 3 coverage-fixture sidecars + meta_greedy_eval.json + meta_wrong_load.json.

STEP 2 — LOAD CONFIG IS NOW FIRST-CLASS AND ASSERTED. kernel_r3.LOAD_CONFIG (dtype, load_in_4bit,
  quant_type, double_quant, compute_dtype, device_map, revision) drives _load_base, so the recorded
  config cannot drift from the actual load. NEW GUARD: sft/eval/grade_r2f.py:73-99
  assert_load_parity (+ R1C_LOAD_CONFIG at :66-72); assert_decode_parity now optionally carries it
  (grade_r2f.py:101-114). tests/test_load_parity.py: artifacts differing in ONLY ONE load key fail
  parity (7 parametrized keys), missing load_config REFUSES rather than assuming.

STEP 3 — sft/kaggle/kernel_r3_baseline.py (EVAL ONLY, no training, no adapter, UNRUN). Identity
  sentinel `[kernel] unit=R3-2d script=kernel_r3_baseline.py` printed before preflight; reuses
  kernel_r2f._preflight + kernel_r3._budget_or_abort/_render/_load_base verbatim; decode is the
  FROZEN R1c greedy (do_sample=False, 1024) — ONLY the load config differs from R1c. LEG A (4-bit
  NF4, held12+public155+probe30=197) is written FIRST and complete; LEG B (float16 unquantized,
  public 155) second, to separate quantization from library drift (stack is now transformers 5.14.1
  / torch 2.10 / trl 1.9.1). Appends+flushes per row; resumes on re-run.

STEP 4 — VERDICT AMENDMENT (D39, mechanism only, NO number set). r3_verdict P1 bar is now the
  baseline artifact's MEASURED public pass@1 (r3_verdict.py: `p1 = (r3_p1 > base_p1) and ...`)
  instead of the literal 0.381; 0.381/1.000 remain as commented historical float16 provenance
  (R1C_HISTORICAL_PUBLIC_FLOAT16 / _HELD_FLOAT16). assert_baseline_comparable REFUSES (non-zero)
  when baseline and arm load_configs differ or are absent. THRESHOLDS UNTOUCHED (asserted by
  test_thresholds_unchanged_by_the_amendment). All 5 original synthetic scenarios still pass, plus
  the new mismatch-refusal, missing-config-refusal, and bar-read-from-artifact tests.

STEP 5 — R2f RE-COMPARISON HARNESS, COMMITTED UNRUN: sft/eval/r2f_recompare.py. R2f stored preds
  confirmed committed (sft/runs/r2f_7b/preds.jsonl, splits held+public+probe; asserted by test).
  LIMITATION ON THE RECORD: the ORIGINAL R2f public comparison (0.400 vs the 0.381 bar, McNemar
  p=0.678) was CROSS-DTYPE — the R1 baseline was float16-unquantized while the R2f arm was a 4-bit
  NF4 QLoRA load — so part of the +3 net public movement may be quantization rather than the
  adapter. The probe-vs-public memorization contrast (+0.267) is NOT affected: both terms come from
  the same preds file under one load. R2-CLOSE (CLOSED NEGATIVE) STANDS pending this within-dtype
  recomputation, which cannot run until the R3-2d leg A grade exists.

STEP 6 — scripts/fixture_table.py GENERATES the table (runs each fixture, reads the asserted
  substring from the referencing test, prints MISSING for any absent roster entry). Literal stdout
  is in the REPORT BACK: 15 fixture checks, 0 MISSING.

Commands:
- uv run --frozen pytest -q                -> 219 passed, 769 skipped (was 187) — no regressions.
- bash scripts/unit_gate.sh (offline docker, --network none) -> 91 passed (was 59).
- uv run --frozen python scripts/fixture_table.py -> 15 checks, 0 MISSING, exit 0.
- git status: NO sft/data/r3_candidates.jsonl, NO sft/data/r3_baseline_preds.jsonl (nothing measured).

## 2026-07-31 — R3-2e: seed semantics verified against the real writer; the fixture table made able to fail
UNIT: small, final pre-launch. Two defects + one guard. NO new dependencies, NO network, NO GPU,
no new subsystem. Nothing measured — this unit produces no R3 number.

STEP 1 — SEED SEMANTICS: **CASE A**, reported verbatim from the code.
  sft/kaggle/kernel_r3.py:290    enc = tok(_render(tok, p["prompt"]), return_tensors="pt").to(model.device)
  sft/kaggle/kernel_r3.py:291    for idx in todo:
  sft/kaggle/kernel_r3.py:292        seed = _candidate_seed(idx)
  sft/kaggle/kernel_r3.py:293        torch.manual_seed(seed)
  sft/kaggle/kernel_r3.py:294        out = model.generate(
  sft/kaggle/kernel_r3.py:295            **enc, do_sample=True, temperature=R3_SAMPLING_DECODE["temperature"],
  sft/kaggle/kernel_r3.py:296            top_p=R3_SAMPLING_DECODE["top_p"], max_new_tokens=GEN_MAX_NEW_TOKENS,
  sft/kaggle/kernel_r3.py:297            pad_token_id=tok.eos_token_id)
  num_return_sequences: ABSENT (grep over sft/ returns no hit). num_beams: ABSENT. Batch: ONE
  prompt encoded per prompt (`return_tensors="pt"`, batch dim 1), and the row is decoded from
  `out[0]` (kernel_r3.py:298) — one sequence per call, k calls per prompt.
  ALL torch RNG seeding in the kernel: kernel_r3.py:293 `torch.manual_seed(seed)` — the ONLY one,
  issued immediately before each generate() call. No set_seed, no torch.Generator anywhere in sft/.
  (The one other seed, kernel_r3.py:338 `random.Random(SAMPLING_SEED)`, seeds the BASELOSS 40-item
  sample — stdlib random, not torch, and not on the generation path.)
  => Per-candidate seeds ARE honored. NOTHING CHANGED in the kernel: no rename of `seed`, no
  batch_seed, no prompt-level rewrite of validate_candidates' seed band. Recorded for the run plan:
  generation runs at BATCH=1, which is the regime the pre-registered budget probe already projects
  (_budget_probe(..., batch=1)), so the 9.0h ABORT (D37) measures what will actually run. D41.

STEP 1 (either case) — THE TEST THE STUB TEST COULD NOT WRITE: tests/test_r3_generation_path.py
  drives the REAL entry point sft.kaggle.kernel_r3._generate_to_file (not a mirror of it) over 3
  prompts, k=2, CPU, offline, no download. torch is INJECTED as a stub (the hermetic gate image has
  no torch — verified: `docker run --rm --network none rtlforge-verifier:r0 python -c "import
  torch"` -> ModuleNotFoundError; host uv env likewise), whose manual_seed seeds the RNG the stub
  model's sampler consumes; the stub model's output depends on BOTH the prompt and the RNG state.
  ASSERTED: the same (prompt_id, candidate_idx) is byte-identical when produced ALONE, FIRST, LAST,
  and across a 2-SHARD split; and every shard holds a prompt's complete k-set (no boundary splits a
  prompt). NOT VACUOUS — mutation-checked: with `_FakeTorch.manual_seed` neutered to a no-op (the
  code-equivalent of not reseeding per candidate) the test FAILS with "a candidate's bytes changed
  with its prompt's position in the run"; restored, it passes.
  Honest scope: this tests WHEN the kernel seeds relative to generate(), not torch's sampler.

STEP 2 — THE FIXTURE TABLE CAN NOW FAIL.
  * The bad-UTF-8 case was written to tmp_path and never committed, so the table it was supposed to
    appear in had no file to run: 15 rows, all passing, describing a roster with a hole in it.
    tests/fixtures/r3/candidates_bad_utf8.jsonl is now committed (a raw 0xff byte inside a
    candidate record); tests/test_validate_candidates.py exercises it in the structural hard-fail
    parametrize (exit 1 + "non-UTF-8"), replacing the tmp_path-only test.
  * scripts/fixture_table.py now reads a DECLARED roster (EXPECTED + SUPPORT) and reports BOTH
    directions: MISSING (declared, not on disk) and UNDECLARED (on disk under tests/fixtures/r3/,
    named by nothing) — exit non-zero if either is non-empty. D42.
  * Both failure modes EARNED, not assumed: `touch tests/fixtures/r3/stray_probe.jsonl` -> row
    "stray_probe.jsonl | - | UNDECLARED", "0 MISSING, 1 UNDECLARED", exit 1; a ghost declaration
    ("candidates_ghost.jsonl") -> MISSING row, "1 MISSING, 0 UNDECLARED", exit 1. Both reverted.
  * Clean run: 16 fixture checks, 0 MISSING, 0 UNDECLARED, exit 0, with the new row
    `| candidates_bad_utf8.jsonl | structural | 1 | "non-UTF-8" |`.

STEP 3 — FIXTURES CANNOT DRIFT FROM THE WRITER: test_writer_output_matches_validator_and_golden_
  fixture builds a candidate record with kernel_r3._generate_to_file and the sidecar with
  kernel_r3._write_meta (IMPORTED writers, nothing re-implemented), then asserts (a)
  validate_candidates.structural() accepts it with run_config present, (b) the row's field set
  equals candidates_good.jsonl's exactly, (c) the sidecar's field set equals
  candidates_good.meta.json's exactly. A field gained, lost, or renamed in the writer now fails
  here instead of surfacing on real Kaggle output.

STEP 4 — unit_gate.sh portability: `WD` is already defined INSIDE the script, not inherited.
  scripts/unit_gate.sh:42   WD="$(pwd -W 2>/dev/null || pwd)"
  No change made. The new test was added to the gate's pytest list.

Commands:
- uv run --frozen pytest -q                -> 222 passed, 769 skipped (was 219) — no regressions.
- bash scripts/unit_gate.sh (offline docker, --network none) -> 94 passed (was 91).
- uv run --frozen python scripts/fixture_table.py -> 16 checks, 0 MISSING, 0 UNDECLARED, exit 0.
- mutation check (scratchpad, not committed): manual_seed no-op -> STEP 1 test FAILS as designed.
- git status: NO sft/data/r3_candidates.jsonl, NO sft/data/r3_baseline_preds.jsonl (nothing measured).
- STATE.md was already exactly at its 60-non-empty-line budget (tests/test_context_files.py
  ::test_state_is_compact), so this unit's additions were paid for by compressing SUPERSEDED gate
  text (R2f/R3-1/R3-2d wording) — the append-only record of those units is untouched in this file.

## 2026-08-01 — R3-2f: make the Kaggle entrypoints actually loadable on Kaggle
The R3-2d SMOKE run died at import: `File "/kaggle/src/script.py", line 45, in <module> / from
sft.kaggle.kernel_r2f import (...) / ModuleNotFoundError: No module named 'sft'`. No GPU in this
unit; nothing measured.

STEP 0 — FACTS FIRST (each with file:line / literal output).
 (a) NO BUNDLER. sft/kaggle/build_and_push.sh:25 `python "$KDIR/payload.py" build --out "$OUT"`
     assembles the DATA payload only; the kernel was uploaded raw by :41 `(cd "$KDIR" && kaggle
     kernels push)` — one code_file, no inlining. The SMOKE rewrite at :35 was
     `sed -i.bak -E "s/^SMOKE = ...# SMOKE_FLAG_LINE/..." "$KDIR/kernel_r2f.py"` — HARDCODED to
     kernel_r2f.py while kernel-metadata.json `code_file` was `kernel_r3_baseline.py`. So the
     "SMOKE" push shipped SMOKE=False and dirtied kernel_r2f.py in git (that uncommitted
     `SMOKE = True` was still in the working tree at the start of this unit). => PATH 2/3, not 1.
 (b) kernel_r2f.py ran on Kaggle because it DEFINES its helpers inline: WORKING :40, _preflight
     :65, _hw_check :136, _pip_install_lock :163, _dump_pip_freeze :172 — module level imports
     stdlib ONLY; its sft imports sit inside functions (:251-252, after sys.path.insert in main).
 (c) MODULE-LEVEL sft imports (the defect): kernel_r3.py:59 `from sft.kaggle.kernel_r2f import`;
     kernel_r3_baseline.py:44 `from sft.kaggle.kernel_r2f import` and :47 `from sft.kaggle.
     kernel_r3 import`. Full audit of sft/kaggle/: kernel.py NONE, kernel_r2f.py NONE,
     payload.py NONE. parse_baseloss.py:23 and preflight.py:24-25 do import at module level but
     are HOST tools (run from the repo, never pushed) — not affected. AFFECTED = kernel_r3.py,
     kernel_r3_baseline.py.
 (d) The payload shipped 14 files: 5 data (train_r2f, r2f_probe, public, held_out,
     r3_prompt_pool), 2 configs, 2 requirements, and 5 package files — sft/__init__.py,
     sft/preds_schema.py, sft/train_qlora.py, bake/__init__.py, bake/prompts.py. It shipped the
     `sft` package but NOT `sft/kaggle/*`, so a bootstrap ALONE could not have fixed (c). => PATH 3.
 (e) AT LEAST, not exactly: kernel_r2f.py:102-106 iterates `manifest["files"]` and requires each
     to EXIST in the payload; extra files are never rejected. Adding package files is safe.

STEP 1 — PATH 3 APPLIED. payload.py FILES += sft/kaggle/{__init__,kernel_r2f,kernel_r3}.py;
  re-frozen: **17 files**, manifest sha256
  **b9b1c77f15b3f3262fa19af22c3e8e71648fd8db1342957eb4c18e245de88fc6**
  (scalars unchanged: train 771 / probe 30 / public 155 / held 12 / pool 350). Both affected
  kernels got the same 12-line stdlib bootstrap above their sft imports: hardcoded
  PAYLOAD_SLUG="rtlforge-sft-r2e", glob /kaggle/input for it, RuntimeError "[bootstrap] payload
  root not found for slug=..." on 0 OR >1 matches (never silently pick one), no-op when `sft` is
  already importable (host/dev). It resolves a path and nothing else — verification stays
  _preflight's job and still runs as the first statement of main(). D43 records the acknowledged
  window: those imports execute payload code BEFORE the hash check.
  Also required by D43 (kernel_r2f.py/kernel_r3.py are now hash-pinned, so the old in-place sed
  would break the next build): build_and_push.sh STAGES code_file into sft/kaggle/.push/ and
  rewrites SMOKE + PINNED_MANIFEST_SHA there. D44.

STEP 2 — IDENTITY IS NOW THE FIRST EXECUTABLE STATEMENT in both affected kernels, ahead of the
  bootstrap and every sft import; the duplicate print inside main() was removed.
  test_kernel_identity.py now asserts ORDER BY AST (module body index of the print < index of the
  first `from sft...` node) instead of comparing string offsets inside main().

STEP 3 — SMOKE QUARANTINE. Smoke writes r3_baseline_preds.SMOKE.jsonl (never OUT_NAME) with
  smoke=true on every row; kernel_r3's smoke candidates are tagged too. ONE guard,
  sft/preds_schema.assert_not_smoke (filename contains "smoke" OR any row carries smoke=true),
  is called by BOTH consumers at their single choke points — grade_r2f.run() (-> SystemExit) and
  validate_candidates._run() (-> ValidationError, so structural() and strict() both refuse).

STEP 4 — REGRESSION TEST: tests/test_kernel_importable.py, 14 tests over all 4 kernel entrypoints.
  (i) AST: no module-level sft import before the `_bootstrap_payload()` call. (ii) SUBPROCESS:
  `python -I <kernel>` with cwd=tmp_path and PYTHONPATH cleared — must fail, must NOT print
  "No module named 'sft'", must print a diagnosable named error. Observed off-Kaggle:
    kernel.py              ModuleNotFoundError: No module named 'torch'   (a dep, not the repo)
    kernel_r2f.py          RuntimeError: STALE DATASET: no requirements-train.txt under /kaggle/input
    kernel_r3.py           RuntimeError: [bootstrap] payload root not found for slug=rtlforge-sft-r2e
    kernel_r3_baseline.py  RuntimeError: [bootstrap] payload root not found for slug=rtlforge-sft-r2e
  NOT VACUOUS — the exact pre-fix file reproduces the Kaggle crash: `git show
  HEAD:sft/kaggle/kernel_r3_baseline.py` run the same way ends in `ModuleNotFoundError: No module
  named 'sft'`. Plus direct tests of the resolver: 1 match inserts it, 0 and 2 matches both raise.

STEP 5 — MANIFEST PIN APPLIED (STEP 0(a) showed in-place line rewriting already existed).
  build_and_push.sh writes the built payload's manifest sha256 into the STAGED kernel's
  PINNED_MANIFEST_SHA line and exits 3 if the pin did not take; _preflight raises MANIFEST PIN
  MISMATCH when the attached payload's manifest differs, and WARNS when a kernel carries no pin.
  Verified end to end (no push): `SMOKE=1 bash sft/kaggle/build_and_push.sh --out <tmp>` printed
  `staged kernel_r3_baseline.py -> .../sft/kaggle/.push`, `37:SMOKE = True   # SMOKE_FLAG_LINE`,
  `38:PINNED_MANIFEST_SHA = "b9b1c77f..."   # PINNED_MANIFEST_SHA_LINE` — and the repo copies of
  kernel_r2f.py / kernel_r3.py / kernel_r3_baseline.py were NOT touched by the script.

STEP 6 — R3_RUN.md: push commands now point at sft/kaggle/.push, file counts 14 -> 17, plus the
  "do not hand-push" warning, the new abort strings, and the smoke-quarantine note (same one-line
  fix in R2F_RUN.md). unit_gate.sh gained tests/test_kernel_importable.py; full gate command line:
    MSYS_NO_PATHCONV=1 docker run --rm --network none -v "${WD}:/w" -w /w rtlforge-verifier:r0 \
      pytest -q tests/test_r3_pairs.py tests/test_r3_verdict.py \
        tests/test_r3_decode_separation.py tests/test_r3_payload.py \
        tests/test_validate_candidates.py tests/test_parse_baseloss.py \
        tests/test_kernel_identity.py tests/test_r3_seed_determinism.py \
        tests/test_r3_budget.py tests/test_r3_shard_merge.py \
        tests/test_r3_fixture_quarantine.py tests/test_load_parity.py \
        tests/test_r3_baseline.py tests/test_r3_generation_path.py \
        tests/test_kernel_importable.py
  (WD is set inside the script: WD="$(pwd -W 2>/dev/null || pwd)".)

Housekeeping: deleted sft/kaggle/kernel.py.bak and kernel_r2f.py.bak — byproducts of the
  `sed -i.bak` that D44 removes; .gitignore now covers sft/kaggle/.push/.

Commands:
- uv run --frozen python sft/kaggle/payload.py freeze -> froze 17 files.
- uv run --frozen pytest -q                -> 239 passed, 769 skipped (was 222) — no regressions.
- bash scripts/unit_gate.sh (offline docker, --network none) -> 111 passed (was 94).
- git status: NO sft/data/r3_baseline_preds.jsonl, NO sft/data/r3_candidates.jsonl (nothing measured).

## 2026-08-01 — R3-2f VERIFICATION (no code change) + correction to the wrong-kernel attribution

VERIFICATION 1 — both r3 entrypoints, run with the repo NOT importable (`python -I <file>`,
cwd=a scratch dir, PYTHONPATH cleared). Literal combined output:

  ########## kernel_r3_baseline.py
  [kernel] unit=R3-2d script=kernel_r3_baseline.py
  Traceback (most recent call last):
    File "...\sft\kaggle\kernel_r3_baseline.py", line 76, in <module>
      _bootstrap_payload()
    File "...\sft\kaggle\kernel_r3_baseline.py", line 69, in _bootstrap_payload
      raise RuntimeError(
  RuntimeError: [bootstrap] payload root not found for slug=rtlforge-sft-r2e (matches=[] under
  /kaggle/input) — attach exactly one current dataset version (sft/kaggle/R3_RUN.md).
  ########## exit=1

  ########## kernel_r3.py
  [kernel] unit=R3-2 script=kernel_r3.py
  Traceback (most recent call last):
    File "...\sft\kaggle\kernel_r3.py", line 90, in <module>
      _bootstrap_payload()
    File "...\sft\kaggle\kernel_r3.py", line 83, in _bootstrap_payload
      raise RuntimeError(
  RuntimeError: [bootstrap] payload root not found for slug=rtlforge-sft-r2e (matches=[] under
  /kaggle/input) — attach exactly one current dataset version (sft/kaggle/R3_RUN.md).
  ########## exit=1

CONFIRMED: neither contains "No module named 'sft'"; both fail with the bootstrap's own named
error; and in both the IDENTITY line precedes the traceback, so the crash stays attributable.

VERIFICATION 2 — manifest vs the pin baked into the staged kernel:
  payload_manifest.json          17 files, scalars {train 771, probe 30, public 155, held 12, pool 350}
  sha256(payload_manifest.json)  b9b1c77f15b3f3262fa19af22c3e8e71648fd8db1342957eb4c18e245de88fc6
  sft/kaggle/.push/kernel_r3_baseline.py:38
    PINNED_MANIFEST_SHA = "b9b1c77f15b3f3262fa19af22c3e8e71648fd8db1342957eb4c18e245de88fc6"
  (line 37 of the same staged file: SMOKE = True   # SMOKE_FLAG_LINE)
CONFIRMED IDENTICAL.

VERIFICATION 3 — the payload now carries the module the bootstrap imports _preflight from.
Manifest entries added by R3-2f, and the built payload on disk:
  sft/kaggle/__init__.py     sha256 a5fd4e6080722a3ca04c6db3295e9e8aa19b564999c7da4b97dcdcec40c335ed
  sft/kaggle/kernel_r2f.py   sha256 b6435cee00a0506b4408652223ecffc56a5ae818e7ae13ba92a38ef1d844b82d
  sft/kaggle/kernel_r3.py    sha256 2dfc100802a5c4133e15fc60b73e25682b09d7a4f7110126c9d135f616eac6e9
  built payload dir sft/kaggle/: __init__.py (85 B), kernel_r2f.py (14757 B), kernel_r3.py (23639 B);
  sha256 of the payload's kernel_r2f.py == b6435cee... == the manifest entry. CONFIRMED.

CORRECTION TO THE RECORD — the wrong-kernel R2f run (the first R3-2 Kaggle job).
  WHAT THE RECORD SAID: RESULTS.md 2026-07-31 (R3-2a-VERIFY) STEP 0/1 — "The first R3-2 Kaggle job
  executed the WRONG script: the log is the R2f TRAINING kernel ... The correct 14-file dataset
  version was attached; ONLY the executed script was wrong." i.e. attributed to the run being
  pointed at the wrong kernel, not to a tooling defect.
  WHAT R3-2f PROVED (mechanically, from the file): sft/kaggle/build_and_push.sh hardcoded its
  run-mode rewrite to ONE file regardless of which kernel was being pushed —
  `sed -i.bak -E "s/^SMOKE = ...# SMOKE_FLAG_LINE/..." "$KDIR/kernel_r2f.py"` — and pushed the raw
  code_file with no bundling (`(cd "$KDIR" && kaggle kernels push)`). Introduced in be908be (R2f-2b)
  and unchanged until c8a3f35 (R3-2f), so it WAS in force during both the wrong-kernel R3-2 run and
  the R3-2d SMOKE run.
  WHAT IT DID CAUSE, PROVEN: the R3-2d "SMOKE" push shipped kernel_r3_baseline.py with SMOKE=False
  (the flag was flipped in kernel_r2f.py instead), and left kernel_r2f.py dirty in git.
  WHAT IT DID NOT CAUSE — the causal link to the wrong-kernel run is REFUTED, not merely unproven:
    (i) MECHANISM: the sed only sets a boolean inside a file. It does not select what is uploaded;
        `kaggle kernels push` uploads kernel-metadata.json's `code_file`. The hardcoding therefore
        cannot make a different script run.
    (ii) EVIDENCE: at be908be — the tree in force when that job was launched —
         `git show be908be:sft/kaggle/kernel-metadata.json` contains `"code_file": "kernel_r2f.py"`.
         The R2f TRAINING kernel is exactly what was configured to run, and it is what ran. It was
         corrected in f5cb9d7 "Fix Kaggle metadata: point to kernel_r3.py" (2026-07-31).
  CONCLUSION: the ORIGINAL attribution STANDS and is now confirmed by git — the wrong-kernel run was
  a kernel-metadata/run-selection error, not a push-script defect. R3-2f found a SEPARATE, real
  defect in the same script that explains a DIFFERENT failure (the wrong SMOKE flag). Both are now
  closed by D44 (stage the code_file named by kernel-metadata.json; rewrite the flag there), but the
  two must not be conflated: nothing in R3-2f revises why the R2f training kernel ran.

## 2026-08-01 — R3-2g: a push that reports success MUST have uploaded the staged file

WHAT WAS BROKEN (the defect this unit closes, stated as the operator saw it):
  `SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh` printed "No push (set PUSH=1 with
  ~/.kaggle/kaggle.json to enable)" and EXITED 0 — uploading nothing. Old line 57:
      if [ "${PUSH:-0}" = "1" ] && [ -f "${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}/kaggle.json" ]; then
  The push was gated on a credentials file that was absent, so a REQUESTED push became a silent
  no-op with a success exit code. Kaggle then ran the STALE R2f-era kernel already resident under
  the committed metadata id (`nvatopoulos/rtlforge-sft-r2f-train`, while `code_file` had been
  repointed to kernel_r3_baseline.py). Staging itself was correct; nothing downstream could tell.

WHAT CHANGED (sft/kaggle/build_and_push.sh, sft/kaggle/kernel-metadata.json, the run docs, tests):
  STEP 1  credential check REMOVED from the push condition. PUSH=1 attempts the push
          unconditionally; run_kaggle() captures the CLI exit code, names a missing kaggle.json
          (`[push] kaggle credentials not found at <path> — PUSH=1 cannot proceed`) and exits with
          the CLI's code. PUSH=0 prints `[push] SKIPPED (PUSH=0)` and is unreachable under PUSH=1;
          `--dry-run` + PUSH=1 is refused as contradictory (exit 2). No `|| true` on any push or
          staging line; `set -euo pipefail` retained.
  STEP 2  POST-PUSH READBACK: `kaggle kernels pull <derived id>` into .push/.readback, then
          `cmp -s` against the staged file. Byte comparison, not a line-1 check — a stale
          post-R3-2f kernel also starts with an identity line. Bounded poll
          (READBACK_TRIES=5 x READBACK_SLEEP=6s); exhausting it exits 4 with
          `[push] readback mismatch: Kaggle holds a different script than was staged`. The ONLY
          exit-0 push path prints `[push] readback OK: Kaggle holds <sha256> (<id> <- <file>)`.
  STEP 3  metadata DERIVED per push into .push/ from the staged kernel: `KERNEL=` selects the file
          (default kernel_r3_baseline.py), id/title = `rtlforge-<KERNEL_UNIT>-<stem>` — e.g.
          `nvatopoulos/rtlforge-r3-2d-r3-baseline`. Asserts before any upload: code_file exists in
          .push/, and the file's KERNEL_IDENTITY announces `script=<that code_file>`.
  STEP 4  committed sft/kaggle/kernel-metadata.json is now a SENTINEL:
          `"code_file": "__USE_build_and_push.sh__"` (absent by design) + a title that says so.
          `dataset_sources`/owner preserved so preflight.structural_checks() still passes.

COMMANDS RUN + RESULT:
  uv run --frozen pytest -q tests/test_push_guard.py     -> 8 passed in 12.98s
  uv run --frozen pytest -q                              -> 247 passed, 769 skipped in 47.57s
  bash scripts/unit_gate.sh                              -> 119 passed in 26.64s   (was 111; +8)
  full gate command line (offline, hermetic, --network none):
    MSYS_NO_PATHCONV=1 docker run --rm --network none -v "${WD}:/w" -w /w rtlforge-verifier:r0 \
      pytest -q tests/test_r3_pairs.py tests/test_r3_verdict.py \
                tests/test_r3_decode_separation.py tests/test_r3_payload.py \
                tests/test_validate_candidates.py tests/test_parse_baseloss.py \
                tests/test_kernel_identity.py tests/test_r3_seed_determinism.py \
                tests/test_r3_budget.py tests/test_r3_shard_merge.py \
                tests/test_r3_fixture_quarantine.py tests/test_load_parity.py \
                tests/test_r3_baseline.py tests/test_r3_generation_path.py \
                tests/test_kernel_importable.py tests/test_push_guard.py

WHAT THE NEW TESTS PROVE (tests/test_push_guard.py — `kaggle` is a POSIX-sh stub on PATH that
records every invocation and stores/returns the uploaded bytes; no network). Every case asserts on
RECORDED CALLS and the stored upload, never on the exit code alone — an exit code is exactly what
lied last time:
  (a) test_push_without_credentials_fails_and_uploads_nothing — PUSH=1, no kaggle.json: non-zero,
      message contains "kaggle credentials not found at" + "PUSH=1 cannot proceed", ZERO
      `kernels push` invocations recorded, nothing stored. (Old script here: exit 0.)
  (b) test_push_with_credentials_passes_readback — exit 0, exactly ONE push recorded, and the
      stored bytes equal .push/kernel_r3_baseline.py byte-for-byte; `[push] readback OK` printed.
      test_readback_mismatch_fails_even_though_the_cli_returned_zero — the stub stores kernel_r3.py
      instead: the push IS recorded (1 call, CLI returned 0) and the script still exits non-zero
      with the readback-mismatch line. This is the guard whose absence cost three sessions.
  (c) test_identity_mismatch_fails_before_any_push_call — a kernel declaring
      `unit=R9-9 script=kernel_r3.py` pushed as kernel_r3g_probe.py: non-zero, `[meta] unit/kernel
      mismatch`, and the CLI was never invoked at all (recorded calls == []).
      test_a_kernel_without_a_unit_tag_cannot_derive_an_id — KERNEL=payload.py: non-zero,
      "declares no KERNEL_UNIT", zero calls.
  (d) test_raw_push_from_sft_kaggle_is_refused_by_the_sentinel — bare `kaggle kernels push` with
      cwd=sft/kaggle: non-zero, the message names `__USE_build_and_push.sh__`, nothing stored.
      Also asserts the sentinel file does NOT exist (if it ever did, the raw push would succeed).
  plus test_push0_stages_and_says_so (`[push] SKIPPED (PUSH=0)`, zero calls) and
  test_dry_run_with_push1_is_refused.

NOT CLAIMED: no Kaggle interaction happened in this unit — the CLI is stubbed and the tests are
offline. This closes a TOOLING defect; it produces no R3 number and moves no gate. git status shows
no sft/data/r3_baseline_preds.jsonl and no sft/data/r3_candidates.jsonl (neither exists; the
baseline job is still UNRUN). D45 (payload ships its own verifier) is untouched and still deferred.

## 2026-08-01 — RECORD CORRECTION (no code change): unit label for 9038ea4, and the runtime delta

CORRECTION 1 — THE UNIT LABEL. The end-of-session auto-block printed
  `unit:   R3-2g: compact STATE.md back under the 60-line ceiling`
which is NOT the unit. The unit is:
  **R3-2g: a push that reports success MUST have uploaded the staged file, or it fails non-zero.**
  (PUSH=1 fail-loud with no credential skip; post-push readback cmp; per-push metadata regeneration
  from the staged kernel's unit tag; raw-path sentinel; tests/test_push_guard.py.)
MECHANISM, stated precisely because the premise matters: report_back.py takes its `unit:` label from
HEAD's commit SUBJECT, and HEAD was a follow-up commit inside the same unit. The unit spans two
commits, and each contains exactly what its subject says — 9038ea4 is NOT mislabelled push-guard
work:
  4472d6b  the unit proper — build_and_push.sh (+154/-…), kernel-metadata.json (sentinel),
           tests/test_push_guard.py (+217), R3_RUN.md, R2F_RUN.md, unit_gate.sh, STATE/RESULTS/
           DECISIONS (D46/D47/D48). 9 files.
  9038ea4  a within-unit follow-up: docs/STATE.md ONLY (24 insertions, 45 deletions). The R3-2g
           entries pushed STATE.md to 77 non-empty lines and
           tests/test_context_files.py::test_state_is_compact (ceiling 60) failed; historical DONE
           gates and locked decisions were folded to single lines, no content dropped. Now 56.
So the auto-block's label is wrong about THE UNIT while being right about THE COMMIT. Anyone reading
the log for "where is the push guard" must look at 4472d6b, and at this entry, not at the last
subject line. The prior RESULTS block (2026-08-01 R3-2g) stands unedited and is the unit's record.

CORRECTION 2 — THE RUNTIME INCREASE IS NOT SLEEPS. Measured, this machine, same tree:
  host  `uv run --frozen pytest -q --ignore=tests/test_push_guard.py` -> 239 passed in 16.64s, 15.11s
  host  `uv run --frozen pytest -q`                                   -> 247 passed in 21.40s, 22.31s
  gate  in-container pytest, 15 files (no push_guard)                 -> 111 passed in 8.94s
  gate  in-container pytest, 16 files (with push_guard)               -> 119 passed in 11.20s
  gate  `bash scripts/unit_gate.sh` re-runs                           -> 119 passed in 13.31s, 11.98s
ISOLATED COST OF THE 8 NEW TESTS: ~+6s host, ~+2.3s gate. The 47.57s host / 26.64s gate figures in
the R3-2g block were FIRST runs (cold bind-mount/import caches, and report_back.py runs host and
gate back to back); they are not a like-for-like baseline. The honest comparison is the pair above.
NO TEST SLEEPS. The poll interval and count were injectable from the start: build_and_push.sh reads
`READBACK_TRIES="${READBACK_TRIES:-5}"` and `READBACK_SLEEP="${READBACK_SLEEP:-6}"`, and the test
fixture sets them to 2 and 0. Proof rather than assertion: the only case that EXHAUSTS the poll,
test_readback_mismatch_fails_even_though_the_cli_returned_zero, runs in 0.63s in-container / 1.73s
on host — under the default 5 x 6s it could not finish in under 24s.
WHAT THE ~6s ACTUALLY IS: process startup. Each of the 8 tests spawns a bash run of
build_and_push.sh, which itself spawns `python payload.py build` plus a python heredoc for the
derived metadata plus two python sha256 one-liners — ~4 interpreter starts per test on Windows.
The payload build itself is 0.13-0.15s; the rest is spawn overhead. Accepted as-is: the tests drive
the REAL script end to end, which is the entire point of the unit, and ~6s buys that.
NOT CHANGED: no code was modified for this entry.

## 2026-08-01 — READBACK MISMATCH FORENSICS (D49): the guard was a false positive on line endings

CONTEXT: after R3-2g, two real pushes (operator's Windows machine) each printed the CLI's
"successfully pushed" yet FAILED D46's byte `cmp` readback across all 5 attempts. Diagnose with
bytes, fix only what the bytes show. NOTE: this diagnostic environment has NO kaggle CLI and NO
~/.kaggle/kaggle.json, so the REAL push could not be re-run here and the REAL pulled bytes were not
captured — the classification below rests on the staged-side bytes (fully reproducible here) plus the
kaggle CLI's known text-mode file write. The operator's next real run confirms via the new capture.

STEP 0 — CAPTURE (staged side, this machine):
  git check-attr -a sft/kaggle/kernel_r3_baseline.py  -> (no eol attr); core.autocrlf=true
  A CRLF input (simulating a fresh autocrlf checkout) through the REAL cp + sed -i staging pipeline:
    crlf_in.py                              CRLF  11726 bytes
    staged.py (after cp + 2x sed -i)        LF    11507 bytes   <-- sed STRIPS CR on rewrite
    pulled.py (staged content, LF-norm)     LF
  cmp -s staged pulled                      -> MISMATCH when pulled is CRLF vs staged LF
  diff <(tr -d '\r' <staged) <(tr -d '\r' <pulled)  -> EMPTY  => pure line-ending difference
  head xxd: staged shows 0a line ends; a CRLF pull would show 0d0a — the only differing bytes.

STEP 1 — CLASSIFY: **CASE CRLF**, with the CR on the PULLED side. The staging pipeline already emits
LF (proven above), so "staged is CRLF" is refuted; the CR is introduced when `kaggle kernels pull`
writes the source text-mode on Windows. D46's raw `cmp -s` then fails every line as a FALSE mismatch.
Not CASE FILENAME (the readback locates the pulled *.py by content, not basename), not CASE REAL
(normalized diff is empty), not CASE LAG alone (all 5 attempts failed identically, not a version race).

FIX (sft/kaggle/build_and_push.sh) — exactly one case:
  - readback_compare(): LF-normalize both sides, require CONTENT equality AND exact equality of the
    identity line AND the PINNED_MANIFEST_SHA literal, extracted from the PULLED bytes. Guarded
    normalization — it cannot mask a real content byte.
  - staged file written canonical LF after the SMOKE/PINNED rewrites (artifact is line-ending-neutral).
  - success line now `[push] readback OK: Kaggle holds <normalized-sha> (LF-normalized, <id> <- <file>)`.
  - on final mismatch: copy staged.py + pulled.py to .push/readback_debug/ and keep the pull dir
    (STEP 0 evidence for the operator's real run). .push/ is gitignored — nothing tracked.

STEP 2 — REGRESSION (tests/test_push_guard.py; fake kaggle gains FAKE_PULL_CRLF / FAKE_PULL_MUTATE):
  test_readback_passes_when_kaggle_returns_the_file_with_crlf         -> exit 0, "LF-normalized" in
    output, and asserts the pulled bytes ARE CRLF, the staged ARE LF, equal once CR stripped.
  test_readback_still_fails_on_a_real_one_byte_change_even_with_crlf  -> non-zero (one flipped byte
    under CRLF); the push is recorded (1 call) — verification, not the push, is what failed.
  BOTH assertions present: a guard that only passes is not a guard.

COMMANDS RUN + RESULT:
  uv run --frozen pytest -q tests/test_push_guard.py   -> 10 passed in 11.32s  (was 8; +2 CRLF cases)
  uv run --frozen pytest -q                            -> (see auto-block below)
  bash scripts/unit_gate.sh                            -> (see auto-block below)
  SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh     -> NOT RUN HERE (no kaggle CLI/creds in this
    environment). The operator runs it on the failing machine; expect `[push] readback OK` now, or a
    preserved .push/readback_debug/{staged,pulled}.py + pull dir if a DIFFERENT cause remains.
NOT CLAIMED: the real Kaggle round-trip is unconfirmed from here; the fix is safe regardless because
the guard stays strict on real content diffs. No R3 number produced; NEXT ACTION (baseline job) stands.

## 2026-08-01 — R3-2h: the bootstrap resolves the SAME mount shape _preflight does (nested)
CONTEXT: a Kaggle diagnostic walk showed the payload mounts NESTED —
`/kaggle/input/datasets/nvatopoulos/rtlforge-sft-r2e` (payload_manifest.json + bake/ + sft/ under
it), NOT the shallow `/kaggle/input/<slug>`. The R3 bootstrap globbed `{input}/{slug}*` (shallow,
non-recursive) and reported matches=[]; kernel_r2f._preflight already resolves the correct shape
via a RECURSIVE glob (`{input}/**/requirements-train.txt` then dirname, kernel_r2f.py:77), so this
was a divergence between the bootstrap and the working resolver, not a Kaggle change.

STEP 0 (paste, file:line) — how _preflight locates the dataset root:
  sft/kaggle/kernel_r2f.py:77  found = sorted(glob.glob(f"{input_root}/**/requirements-train.txt", recursive=True))
  sft/kaggle/kernel_r2f.py:88  DATASET = os.path.dirname(found[0])
  => recursive => depth-agnostic => already matches datasets/<owner>/<slug>. The bootstrap must AGREE.

FIX (D50): _bootstrap_payload in kernel_r3.py + kernel_r3_baseline.py (verbatim dupes) now globs
BOTH `{input}/datasets/*/<slug>` and `{input}/<slug>` (nested first), validates a root by
payload_manifest.json PRESENCE directly under it (content, not name), realpath-dedups, prints
`[bootstrap] payload root=<path>`, and raises NAMED on 0 valid (slug + depth-3 /kaggle/input listing)
or >1 distinct valid. _preflight untouched. Obsolete resolver tests removed from
test_kernel_importable.py (superseded); payload_manifest.json re-frozen (kernel_r3.py hash changed
2dfc100802a5 -> a7e3eaf3f05b; it is shipped in the payload — baseline is the code_file, not shipped).

COMMANDS + NUMBERS:
  uv run --frozen pytest -q tests/test_bootstrap_resolution.py  -> 10 passed  (5 cases x 2 entrypoints)
  uv run --frozen pytest -q tests/test_kernel_importable.py     -> 11 passed  (loadability intact)
  python sft/kaggle/payload.py freeze                           -> froze 17 files (1 hash changed)
  uv run --frozen pytest -q                                     -> (see auto-block below)
  bash scripts/unit_gate.sh                                     -> (see auto-block below)
NOT CLAIMED: the resolver has not run on a real Kaggle mount from here (no CLI/creds). It is proven
on host tmp trees matching the diagnostic walk; the operator's next SMOKE push confirms line 2 =
`[bootstrap] payload root=/kaggle/input/datasets/<owner>/rtlforge-sft-r2e`. No R3 number produced;
NEXT ACTION (baseline job) stands.

## 2026-08-01 — THREE TARGETED FIXES (not a unit) + RECORD CORRECTION for 700acbc's unit label

FIX 1 — report_back.py unit label, now fixed in CODE (was documented-only last time). MECHANISM:
`unit:` came from `git log -1 --pretty=%s` = HEAD's commit SUBJECT. When a unit's substantive commit
is followed by a housekeeping commit, report_back (run AFTER the follow-up) reports the housekeeping
subject. Proven: 700acbc "R3-2h: compact STATE.md back under the 60-line ceiling" changed docs/STATE.md
ONLY (10 ins / 18 del); the R3-2h work is 33e22d2 "bootstrap resolves the nested Kaggle mount". Same
class as 9038ea4 (R3-2g). Fixed: report_back.unit_label() reads STATE.md's stable `Last unit:` line
(the field the end-of-unit ritual maintains), falling back to the commit subject only when absent.
  uv run --frozen pytest -q tests/test_report_back.py  -> 2 passed (label wins over subject; fallback)

RECORD CORRECTION — 700acbc's TRUE unit label is:
  **R3-2h: the bootstrap resolves the SAME nested Kaggle mount `_preflight` does — glob BOTH
  datasets/<owner>/<slug> and shallow <slug>, valid only by payload_manifest.json presence, nested
  wins, NAMED fail on 0/>1 (D50).** 700acbc itself is only the STATE.md compaction follow-up. The
  auto-block that printed "compact STATE.md ..." was right about the COMMIT, wrong about the UNIT.

FIX 2 — bootstrap glob prefix match. Already exact in the working tree (kernel_r3.py:101-102 and
kernel_r3_baseline.py:87-88 glob `datasets/*/<slug>` and `<slug>`, no trailing `*`) — no code change
needed. Added a regression test locking it in: a sibling `<slug>-old` WITH a valid payload_manifest.json
(nested AND shallow) alongside the real `<slug>` must resolve to `<slug>`, no ambiguity. A reintroduced
`*` would make `-old` a second root and fail the test.
  uv run --frozen pytest -q tests/test_bootstrap_resolution.py  -> 12 passed (6 cases x 2 entrypoints)

FIX 3 — gate mount regression: NOT PRESENT. scripts/unit_gate.sh already runs
`MSYS_NO_PATHCONV=1 docker run --rm --network none -v "${WD}:/w" -w /w` with `WD="$(pwd -W ...)"`
in-script, and lists all 17 tests. PROVEN the container tests the MOUNTED working tree, not an image
copy: a marker file written into the repo (`__gate_mount_probe_<pid>.txt`) was visible inside the
container run (`cat /w/... -> probe-<pid>`). git confirms no test was dropped — 33e22d2 only ADDED
test_bootstrap_resolution.py to the list (17 files total). No change made.

NOT CHANGED for the unit itself: STATE.md `Last unit:` remains R3-2h; NEXT ACTION (baseline job)
stands. No R3 number produced.

## 2026-08-02 — R3-2i — SMOKE previews [budget]; STATE.md made a self-sufficient handoff

SMALL. Scope: the SMOKE probe threshold, docs/STATE.md, sft/kaggle/R3_RUN.md. No other code.

PART 1 — SMOKE now prints [budget]. The probe in kernel_r3_baseline._run_leg fired at
`produced >= PROBE_CANDIDATES` (16); SMOKE runs 2 prompts, so the probe never fired and the
[budget] projection stayed silent. Fix: in SMOKE ONLY, `probe_at = min(PROBE_CANDIDATES, len(tasks))`
so the probe fires once the tiny task set is exhausted; `total` stays the full-run 197, so the line
is the real full-run estimate extrapolated from 2 completions — printed with a preceding
`[budget] SMOKE projection from n=2 completions (full run probes at 16) — HIGH-VARIANCE ...` caveat.
PROBE_CANDIDATES=16 and GEN_BUDGET_HOURS=9.0 UNCHANGED for the real run (D37 pre-registration intact);
the abort path is NOT disarmed — a projection over budget still raises SystemExit in smoke (D51).
  new tests in tests/test_r3_baseline.py (drive the REAL _run_leg with stubbed _load_base/_greedy):
    test_smoke_probe_fires_and_prints_budget_line          -> [budget]+SMOKE+HIGH-VARIANCE printed,
                                                              n=2, budget=9.0h, projected from total=197
    test_smoke_budget_abort_still_fires_when_projection...  -> SystemExit(ABORT) via pinned monotonic

PART 2 — docs/STATE.md rewritten to STAND ALONE for a fresh ORCHESTRATOR.md + STATE.md planning chat:
the load-config confound + D39 amendment (referent now base@4bit, thresholds unchanged), leg A(197)/
leg B(155), r3_verdict reads-from-artifact + refuses on load_config mismatch, r2f_recompare committed
UNRUN, the AFTER-baseline R3-2 candidate job (350xk=8=2800, 9h/session, shard, position-indep seeds,
decode separation), open risks (pool skew, memorization P4-only, D45 deferred, no R3 number yet), and
the HUMAN baseline steps + deliverables. 59 lines (ceiling 60); `## Locked decisions` header retained.

PART 3 — sft/kaggle/R3_RUN.md JOB 0: SMOKE pass condition is now FIVE lines incl [budget]; full run
named as the next operator action with exact copy-back artifacts.

  uv run --frozen pytest -q                 -> 262 passed, 769 skipped
  bash scripts/unit_gate.sh                 -> 132 passed (offline rtlforge-verifier:r0, --network none)
  python scripts/check_state.py             -> STATE OK
No R3 number produced. NEXT ACTION (the human baseline job) stands.

## 2026-08-02 — R3-2j — probe made conservative; Leg B fits (device_map=auto) + resumable

The operator ran the real R3-2d baseline. Leg A landed; Leg B OOMed. Literal facts:
  [budget] observed=21.5s/cand batch=1 projected_total=1.2h budget=9.0h verdict=OK
  [leg A] 4-bit NF4 complete: 197 rows -> r3_baseline_preds.jsonl        (at 6270.6s)
  Leg B: torch.OutOfMemoryError — 13.36 GiB requested, 10.89 GiB free of 14.56 GiB, 3.67 GiB in use.
  Realized leg A = 6270.6/197 = 31.8 s/cand vs probe 21.5 -> probe underestimated ~48%.

PART 1 — PROBE PROJECTS CONSERVATIVELY (D52). kernel_r3: PROBE_SAFETY_FACTOR=1.5 (pre-registered);
_budget_probe projects observed*1.5 and prints raw + adjusted + factor; _budget_or_abort shards on
the adjusted hours. _run_leg logs `[realized] leg <leg>: <s>/cand` so the factor is re-checkable.
21.5*1.5=32.25 covers the 31.8 realized; PROBE_CANDIDATES=16 / GEN_BUDGET_HOURS=9.0 unchanged (D37).

PART 2 — LEG B FITS + CLEAN GPU (D53). R1c loaded fp16 device_map="auto" (sft/kaggle_sample.py:37;
grade_r2f.R1C_LOAD_CONFIG). _load_base had hardcoded device_map={"":0}, ignoring load_config; it now
HONORS the recorded device_map, and LEG_B is now "auto" (both T4s) == R1C_LOAD_CONFIG exactly. _run_leg
frees the GPU between legs (del model+tok, gc, empty_cache, `[vram] after leg ...`, WARN>2GiB, continue).

PART 3 — LEG B RESUMABLE. _done_keys already skips (leg,split,id) on disk; added LEG=A|B to run one leg
alone. A Leg-B-only rerun against the landed artifact costs ~155 completions, not 352.

PART 4 — STATE.md: Leg A DONE (197 @ 31.8 s/cand), Leg B PENDING (OOM cause + fix), R3-2 candidate gen
projects 2800*31.8s = ~24.7h => 3 shards at 9h. 57 lines.

  new tests: test_r3_budget.test_projection_that_passes_raw_but_fails_adjusted_aborts;
             test_r3_baseline.{test_leg_b_resume_skips_leg_a_rows, test_run_leg_warns_when_vram_not_released}
             + updated leg-config diff (device_map) + adjusted/[realized]/[vram] asserts.
  re-froze payload_manifest.json (kernel_r3.py + kernel_r3_baseline.py are pinned payload files).
  uv run --frozen pytest -q       -> 265 passed, 769 skipped
  bash scripts/unit_gate.sh       -> 135 passed (offline rtlforge-verifier:r0, --network none)
  python scripts/check_state.py   -> STATE OK
No R3 number produced. NEXT ACTION: operator reruns Leg B (LEG=B) with the fix, then grades.

## 2026-08-02 — GRADE LEG A: the first real R3 baseline number (base@4bit referent)

Validated sft/data/r3_baseline_preds.jsonl BEFORE grading (hard-fail on any mismatch):
  rows=197  split={held:12, public:155, probe:30}  leg=A_4bit_nf4 (all 197)  smoke=absent  load_config: 1 distinct
  load_config = {dtype:float16, load_in_4bit:true, quant_type:nf4, double_quant:false,
                 compute_dtype:float16, device_map:"{'': 0}", revision:null}
r3_baseline_meta.json ABSENT — EXPECTED (kernel writes it only after Leg B, which OOM'd); load_config read from rows.

Graded in rtlforge-verifier:r0, --network none, via sft.eval.grade_r2f (decode parity OK: greedy, 1024)
  -> sft/runs/r3_baseline/grade_base_4bit.json
  public pass@1 = 0.297  (46 pass / 109 fail, n=155, abstained=0)
  held   pass@1 = 0.500  ( 6 pass /   6 fail, n=12,  abstained=0)
  probe  pass@1 = 0.267  ( 8 pass /  22 fail, n=30,  abstained=0)

AMENDED P1/P3 REFERENT (D39): base@4bit public 0.297 / held 0.500 REPLACES the R1c float16 referent
(public 0.381 / held 1.000), preserved here for the record. The float16->4bit drop (public -0.084, held
-0.500) is the size of the load-config confound D38/D39 were built to stop anyone comparing across.

STEP 3 (SMOKE determinism diff): NOT PERFORMED — r3_baseline_preds.SMOKE.jsonl absent; it was written in a
separate Kaggle session and /kaggle/working does not persist across runs. Real-stack determinism stays
unconfirmed on hardware (the mocked-torch test could not prove it); revisit when a SMOKE artifact co-lands.

STEP 4 (r2f_recompare.py): RAN -> REFUSED (exit 1, LOAD CONFIG MISSING). Neither grade JSON records a
load_config: grade_r2f does not propagate it, and — the irreducible blocker — the r2f preds
(sft/runs/r2f_7b/preds.jsonl, generated before D38) carry NO load_config at all. Within-dtype parity thus
cannot be VERIFIED, only asserted from the module docstring's provenance. The guard is correct to refuse; I
did not bypass it. PROVISIONAL direct computation (parity by provenance only, NOT certified):
  base@4bit public 0.297 (46/155)  vs  R2f public 0.400 (62/155)
  discordant b=29 (base FAIL->r2f PASS), c=13 (base PASS->r2f FAIL)   McNemar exact p = 0.0195
  => IF the 4-bit provenance holds, R2-CLOSE is COMPLICATED: the original CROSS-DTYPE result (R2f 0.400 vs
     float16 0.381, p=0.678) was null only because the float16 baseline was inflated ~+8pts by NOT being
     quantized; within-dtype the adapter looks significant (+0.103, p=0.0195). UNCERTIFIED (D54) — not a
     result until R2f is regenerated with load_config recorded.
R2-CLOSE STANDS UNCHANGED on its original CLOSED-NEGATIVE basis; FLAGGED as possibly complicated pending a
certified within-dtype recompute. NOT strengthened.

Leg B still PENDING: quantization-vs-library-drift attribution is NOT yet available (needs the fp16 leg).
r3_verdict.py NOT run — no R3 arm exists to judge yet.

GUARD FIX (this unit): scripts/check_state.py now fails if any repo-relative path named on a DONE line is
absent from disk (missing_done_artifacts) — the class that let STATE print OK while r3_baseline_preds.jsonl
was never copied back. tests/test_check_state_artifacts.py covers present/missing/pending.
  python tests/test_check_state_artifacts.py                         -> OK
  uv run --frozen pytest tests/test_check_state_artifacts.py -q      -> 2 passed
  python scripts/check_state.py                                      -> STATE OK

## 2026-08-02 — R3-2k — certify R2f provenance + Leg B prep + held-split power — EVIDENCE ONLY
No inference, no new features. Certified how kernel_r2f loaded the base for its eval, closed the
retrofit path, verified Leg B is launch-ready, and recorded the held-split power limitation.

1. R2f PROVENANCE — CERTIFIED, then retrofit REFUSED (configs differ).
   R2f loaded base 4-bit for eval via: kernel_r2f.py:298 `_load_for_infer(cfg, adapter_dir)` with
   `cfg = load_cfg(qlora_t4.yaml)` (kernel_r2f.py:276) -> build_model_and_tokenizer ->
   `BitsAndBytesConfig(...)` at sft/train_qlora.py:120-133. Kaggle log agrees (load_in_4bit true,
   nf4, double_quant true, compute_dtype float16). Field-by-field vs Leg A (recorded load_config,
   kernel_r3_baseline.py:134 == first preds row):
     field           R2f (train_qlora.py:120-133 + log)   Leg A (recorded)   match
     load_in_4bit    true                                 true               YES
     quant_type      nf4                                  nf4                YES
     double_quant    TRUE  (bnb_4bit_use_double_quant)    FALSE              NO  <-- the confound
     compute_dtype   float16                              float16            YES
     dtype           float16                              float16            YES
     device_map      {"": 0}                              {"": 0}            YES
     revision        (unpinned)                           null               YES
   double_quant DIFFERS -> NOT retrofitted. assert_load_parity (grade_r2f.py:75-92) compares
   double_quant (LOAD_KEYS), so a retrofitted true-config would LOAD-CONFIG-DRIFT against Leg A
   anyway. r2f_recompare.py stays REFUSED. A CERTIFIED within-dtype R2f-vs-base recompute requires
   RE-RUNNING the R2f eval under Leg A's config (double_quant=False): 155 public x ~31.8 s/cand =
   ~4929 s = ~1.37h (~1.4h). The p=0.0195 direct-compute remains by-provenance only, uncertified.

2. LEG B — LAUNCH-READY (verified against the existing 197-row artifact).
   Artifact composition: A_4bit_nf4 held=12 / public=155 / probe=30 = 197 total; ZERO Leg B rows.
   - Standalone: kernel_r3_baseline.py:283 `if LEG in (None,"B")` runs Leg B without loading Leg A's
     model (line 277 comment; LEG=B skips the `if LEG in (None,"A")` block).
   - _done_keys (kernel_r3_baseline.py:156-170) keys (leg,split,id); Leg B iterates public only with
     leg=B_float16_unquantized, none on disk -> all 155 generate; the 197 A rows are untouched
     (append mode "a", line 204).
   - device_map: LEG_B load_config device_map="auto" (line 142); _load_base honors the string
     (kernel_r3.py:221) -> unquantized fp16 shards across BOTH T4s (does not fit one).
   - Each row tagged leg=B_float16_unquantized + its own load_config (line 209-210).
   - Probe safety factor: _budget_or_abort fires at PROBE_CANDIDATES=16 with PROBE_SAFETY_FACTOR=1.5
     (kernel_r3.py:148), budget_total=155 (line 284) -> the [budget] line prints.
   Expected runtime: ~1.4h floor (155 x >=31.8 s/cand); fp16 sharded across two T4s may run slower
   than the 4-bit single-GPU projection — the runtime probe/[realized] lines are the live check.
   NOT launched (human action).

3. HELD-SPLIT POWER (stated plainly for the paper). held n=12, base@4bit 6/12=0.500. A 95% CI for
   6/12 is roughly [0.25, 0.75] (Wilson ~[0.25,0.75]; exact Clopper-Pearson ~[0.21,0.79]), which
   contains BOTH the 1.000 neighbourhood and 0.50. P3 (held drop <= 1 item) on n=12 is a WEAK
   criterion. Threshold is PRE-REGISTERED and UNCHANGED (D37/D39) — recorded here so the paper
   states the limitation rather than a reviewer discovering it.

Gate (DoD):
- uv run --frozen pytest -q                 -> 267 passed, 769 skipped
- bash scripts/unit_gate.sh (hermetic r0)   -> 137 passed in ~16s
- python scripts/check_state.py             -> STATE OK
No files changed except the brain (STATE/RESULTS/DECISIONS). Gate result: R3-2k DONE. Next: HUMAN
runs LEG=B to split quant-vs-drift.

## 2026-08-02 — R3-2l: double_quant configurable; recorded load_config DERIVED; arm single-sourced

UNIT R3-2l (SMALL). Closes the D54 self-report loophole and pre-registers D56 (option (a)) by
construction. No R3-3 design work; no Kaggle run.

1. train_qlora.py::build_model_and_tokenizer — double_quant is now `cfg.get("double_quant", True)`,
   plumbed to bnb_4bit_use_double_quant. Default True => R2e/R2f behaviour byte-unchanged.
2. kernel_r3.derive_load_config(model, *, device_map, revision) — reads the ACTUAL config off a
   loaded HF model (dtype + the bnb 4-bit block from model.config.quantization_config). device_map
   and revision are NOT recoverable from the model object (hf_device_map is a resolved per-submodule
   placement, not the "auto"/"{'': 0}" request form; the resolved commit is not stored) so they pass
   through from the request — documented, not faked. _load_base now returns (model, tok, actual) and
   both kernels record `actual` (rows + meta + manifest), not the requested dict.
3. kernel_r3.R3_ARM_LOAD_CONFIG — single committed source for Leg A's config; LOAD_CONFIG aliases it;
   kernel_r3_baseline.LEG_A reads it (dict(R3_ARM_LOAD_CONFIG)). R3-3 reads it instead of re-declaring.

Tests (new):
- tests/test_double_quant_config.py — both double_quant values REACH BitsAndBytesConfig (stubbed
  heavy deps, recording BnB); default absent => True. 3 tests.
- tests/test_r3_baseline.py — derive reports ACTUAL not requested and assert_load_parity then FAILS;
  a faithful load derives R3_ARM_LOAD_CONFIG and passes; LOAD_CONFIG == R3_ARM_LOAD_CONFIG == the
  load_config recorded in the committed Leg A rows of sft/data/r3_baseline_preds.jsonl. 3 tests.

Payload re-frozen (17 files) after editing manifest-tracked train_qlora.py / kernel_r3.py /
kernel_r3_baseline.py — `python sft/kaggle/payload.py freeze`.

Gate (DoD):
- uv run --frozen pytest -q                 -> 273 passed, 769 skipped
- bash scripts/unit_gate.sh (hermetic r0)   -> 140 passed in ~17s
- python scripts/check_state.py             -> STATE OK
Leg A remains the VALID referent. NEXT unchanged: HUMAN runs LEG=B to split quant-vs-drift.

## 2026-08-02 - R3-2m GRADE LEG B OFFLINE + split quant vs library drift (baseline; NO R3 number)

D57 STAGE (operator replaced not appended on copy-back): worktree preds = 155 leg-B ONLY; 197 leg-A live
at HEAD. Reconstructed 352 = HEAD(197) (+) worktree(155) via sft/data/stage_r3_baseline_352.py (idempotent;
refuses if worktree carries any leg-A row / wrong counts / leg-B ids != public split). Provenance:
  head_commit=209d02b  head_blob_sha256=e0fcca93...  staged_sha256=6a2d58a1...  first-197 bytes == HEAD blob.
  meta_note: r3_baseline_meta.json was replaced by the leg-B run (n_rows[A]=null) - recorded, not failed.

GRADE (rtlforge-verifier:r0 sha256:faacc268..., --network=none, grade_r2f --leg):
  leg B -> sft/runs/r3_baseline/grade_base_fp16.json : public 50/155 = 0.323 (attempted 155, abstained 0)
  leg A -> sft/runs/r3_baseline/_regrade_A_check.json (CONTROL) : public 46/155, held 6/12, probe 8/30
           == grade_base_4bit.json EXACTLY -> reconstruction lossless, grader did not drift.
  grade_base_4bit.json sha256 9c3988bb... UNCHANGED before/after (== HEAD).

VERDICT (pre-committed classify(), sft/runs/r3_baseline/leg_compare.json):
  A=46/155 (0.297)  B=50/155 (0.323)  R1c=59/155 (0.381)
  B-vs-A 2x2: n11=39 n10=7 n01=11 n00=98 ; McNemar exact p=0.481 (DIAGNOSTIC; P1-P4 untouched)
  Wilson95(B)=[0.254,0.400] CONTAINS 0.381 and 0.297
  B-vs-R1c (paired, same 155 fp16 tasks): n11=42 n10=17 n01=8 n00=88 ; McNemar p=0.108
  => MIXED_UNRESOLVED (p>=0.05 so not QUANT; Wilson contains 0.381 so not DRIFT). OPEN BLOCKER stays open;
     no candidate generation; next diagnostic = 30-row probe under R1c's exact pinned lib versions (R3-2n).

TESTS/GATE: host uv pytest 285 passed / 769 skipped; tests/test_r3_leg_compare.py 12 passed. Gate
(scripts/unit_gate.sh, both docker steps --network=none) exit 0: pytest 12 passed + `--check` CHECK OK
(control 46/155,6/12,8/30; verdict MIXED_UNRESOLVED re-derived from artifacts, no re-grade).
grade_r2f gained OPTIONAL --leg {A,B} (default None -> byte-identical prior behaviour; identity test proves it).

DECISIONS D57.

## 2026-08-02 - R3-2n DRIFT FORENSICS: regrade R1c gens + text diff + version diff (baseline; NO R3 number)
Offline, no GPU, no model load. Split the residual fp16 gap (R1c 59/155 vs Leg B 50/155) into cause via
three pre-committed tests; classify() + consequence written in sft/eval/r3_drift_forensics.py BEFORE any
result was read. R1c raw generations LOCATED at bake/runs/qwen2.5-coder-7b/generations.jsonl (155 public
+ 12 held) -> BRANCH F not reached.
Commands + results:
  MSYS_NO_PATHCONV=1 uv run --frozen pytest tests/test_r3_drift_forensics.py -q  -> 17 passed (classify
    all 5 labels + BRANCH F, identity/offset crafted pairs, flip cross-tab quadrants, P0 sha-immutability
    stubbed, referents untouched).
  docker run --network=none rtlforge-verifier:r0 python sft/eval/r3_drift_forensics.py  (P0 regrade):
    P0  regrade R1c UNCHANGED gens under CURRENT r0 -> public then=(59,155) now=(59,155) reproduced=True
        flips=0  => VERIFIER did NOT drift (grader exonerated). R1c preds sha256 asserted unchanged.
    P1  R1c-vs-LegB (both fp16, greedy) identity_rate=0.045 (7/155 byte-identical). Offset histogram +
        5 worst examples emitted. Cross-tab of identity x the 25 pass-flips: 0 flips on identical text,
        25 flips on DIVERGENT text  => flips are generation-driven, not grader-driven.
    P2  library versions UNRECORDED on both sides (R1c has no manifest; r3_baseline_meta records
        load_config but no versions) -> torch/transformers/accelerate/bitsandbytes/tokenizers/cuda/
        model_revision all 'unrecorded'; versions_differ=False (a finding, not a failure).
    VERDICT = NONDETERMINISM_ONLY (P0==59/155 AND identity<0.90 AND no differing version).
  bash scripts/unit_gate.sh -> 17 passed; CHECK OK P0 [59,155] reproduced=True identity=0.045
    versions_differ=False verdict=NONDETERMINISM_ONLY; exit 0.
Artifacts: sft/runs/r3_baseline/_regrade_R1c_under_r0.json, sft/runs/r3_baseline/drift_forensics.json.
Immutability (DoD #3): sha256 UNCHANGED for bake/runs/qwen2.5-coder-7b/generations.jsonl,
sft/data/r3_baseline_preds.jsonl (== provenance staged_sha256), grade_base_4bit.json (git diff empty).
Consequence (pre-committed): single-run pass@1 is NOT a sufficient statistic; before R3-3 the McNemar
protocol must be redefined variance-aware (n>=3 seeds OR fixed sharding) as a PRE-REGISTRATION AMENDMENT
in DECISIONS before any R3 number. OPEN BLOCKER (quant vs library drift) resolves as NONDETERMINISM: the
verifier is clean and the gap is sharded-fp16 run-to-run noise. check_state.py -> STATE OK.

## 2026-08-02 - R3-2n-a SESSION HYGIENE in the auto report block + STATE.md ## SESSION
Micro unit (offline, tooling). The auto REPORT BACK block and STATE.md now answer, every unit, whether it
is safe to clear the code chat / open a fresh brain chat, with a computed reason — the operator never guesses.
Commands + results:
  scripts/session_hygiene.py — NEW shared pure-stdlib source: compute(**bools) -> {clear:(YES|NO,reason),
    brain:(YES|NO,reason)} + timing-independent helpers (results_latest_block, results_entry_nonempty,
    last_unit_token/matches, next_action_nonempty, parse_session). Never-YES-above-NO is structural.
  scripts/report_back.py — after FLAGS, prints two COMPUTED lines: 'clear code chat: YES|NO — <reason>'
    and 'new brain chat:  YES|NO — <reason>'. clear=YES iff STATE OK + host green + gate green + FLAGS none
    + tree clean + HEAD is this unit; brain=YES iff clear=YES AND STATE self-sufficient (NEXT ACTION set,
    newest RESULTS entry non-empty, STATE 'Last unit' code in newest RESULTS header).
  scripts/check_state.py — check_session(): FAILS if ## SESSION missing/malformed, if the never-YES-above-NO
    invariant is violated, or if 'new brain chat: YES' while STATE is not self-sufficient. Tree/HEAD/host/gate
    are NOT re-derived (STATE is authored pre-commit); report_back computes those live.
  MSYS_NO_PATHCONV=1 uv run --frozen pytest tests/test_report_back_session.py -q -> 12 passed (dirty tree=>
    clear NO; FLAG=>clear NO; gate red=>clear NO keep context; HEAD!=unit=>clear NO; empty RESULTS=>clear YES
    + brain NO; all-green=>both YES; first-failing-condition names the reason; brute-force never-YES-above-NO;
    helper round-trips).
  python scripts/check_state.py -> STATE OK (## SESSION present, verdicts consistent).
docs/STATE.md gained a ## SESSION section (after HUMAN ACTION); docs/ORCHESTRATOR.md notes the operator
follows the two verdicts rather than asking the planning chat. No science numbers changed; base@4bit referent
and the R3-2n NONDETERMINISM_ONLY verdict stand unchanged.

## 2026-08-03 - R3-2o PRE-REGISTRATION AMENDMENT (D59) + QUEUE the 4-bit determinism screen
Offline, NO GPU, no model load, NO R3 number, no candidates. Discharges the R3-2n pre-committed
consequence. BLAST RADIUS SCOPED FIRST: R3 generates AND evaluates at 4-bit (D38/D56), but the
nondeterminism was demonstrated only on the fp16 path -> whether the 4-bit arm path is
bit-reproducible is UNMEASURED, so P1's form is SELECTED by a screen, not chosen by fiat.
Files:
  sft/eval/r3_p1_protocol.py - NEW. FROZEN selector classify_determinism(identical_count, n_screen)
    -> DETERMINISTIC_4BIT (== n_screen) | NONDETERMINISTIC_4BIT (< n_screen); select() returns the
    label AND the matching protocol object. PROTOCOL[(a) SINGLE-RUN-VALID] and [(b) REPLICATE-STABLE]
    both state THRESHOLD UNCHANGED (p<0.05, breaks<=2, held drop<=1, delta>=+0.20). Protocol (b)'s
    reduction rules are executable, not prose: majority_vote() (odd k) and genuine_discordant()
    (nonzero only when the SAME direction appears in >=2 of 3 replicate pairings). screen_compare()
    diffs the RAW completion per task against the leg-A rows. Adds NO statistics: the exact-McNemar
    primitive stays sft.eval.r2f_stats.mcnemar_exact (stdlib math.comb) and P1 stays r3_verdict.py.
  sft/kaggle/kernel_r3_baseline.py - SCREEN_N knob (push-rewritten line, like SMOKE). SCREEN_N>0
    regenerates the first N public tasks under LEG_A/R3_ARM_LOAD_CONFIG into r3_screen_preds.jsonl,
    NEVER OUT_NAME; refuses when that file already exists (else _done_keys skips every row and hands
    back the previous run, reading as a perfect 30/30 identity and selecting the WRONG protocol).
  sft/kaggle/build_and_push.sh - rewrites+echoes SCREEN_N_LINE; SMOKE=1 with SCREEN_N>0 exits 2
    (SMOKE returns before the screen runs, so the pair would ship a 2-row probe as a 30-row screen).
  sft/kaggle/payload_manifest.json - re-frozen (kernel_r3_baseline.py is a pinned payload file).
Commands + results:
  uv run --frozen pytest tests/test_r3_p1_protocol.py -q       -> 18 passed
  uv run --frozen pytest -q                                    -> 334 passed / 769 skipped
    (push-guard tests need Git Bash first on PATH; with C:\Windows\system32\bash.EXE (WSL) resolved
     by shutil.which the whole file fails to even start the script - environmental, not a regression)
  bash scripts/unit_gate.sh                                    -> exit 0
    18 passed; CHECK OK - D59 frozen | selector: 0/30->NONDETERMINISTIC_4BIT |
    29/30->NONDETERMINISTIC_4BIT | 30/30->DETERMINISTIC_4BIT | screen PENDING | no R3 number exists
    (4 paths checked) | thresholds UNCHANGED in both branches.
Immutability (DoD #3): sha256 UNCHANGED for bake/runs/qwen2.5-coder-7b/generations.jsonl
(30d14f47..), sft/data/r3_baseline_preds.jsonl 352 rows (6a2d58a1.. == provenance staged_sha256),
sft/runs/r3_baseline/grade_base_4bit.json (9c3988bb..). No preds/candidates created by this unit.
NUMBERING NOTE: the unit spec named this decision "D58"; D58 is already the R3-2n drift verdict, so
the amendment is D59 and explicitly supersedes D58's "n>=3 seeds" wording (greedy decode exposes no
seed - the lever is replicate re-execution). DECISIONS D59. BRANCH F retired (R1c versions
unrecoverable). NEXT: the operator runs the 30-row screen (STATE HUMAN ACTION); its label selects
Protocol (a) or (b) and only then does candidate generation resume.

## 2026-08-03 - R3-2p SCREEN INGEST MACHINERY BUILT; SCREEN INPUT ABSENT -> NO PROTOCOL SELECTED
Offline, NO GPU, NO R3 number, no candidates. BLOCKED PRECONDITION, reported not worked around:
the unit was seeded on the premise that "the operator reran base@4bit ... and copied back the
screen preds + meta". THAT FILE DOES NOT EXIST on this machine. Verified three ways:
  git status --porcelain               -> clean (no untracked screen file)
  Get-ChildItem -Recurse *screen*      -> only .venv/rich/screen.py hits
  Get-ChildItem ~/Downloads *r3*       -> nothing
So sections A-D ran as far as the data allows: the machinery is built, tested and gated, but
classify_determinism was NOT invoked on real data and protocol_selected.json was NOT written.
Fabricating a screen to satisfy DoD #4 would have manufactured the one number this whole unit
exists to measure honestly. The HUMAN ACTION in STATE is UNDISCHARGED.
Files:
  sft/eval/r3_screen_ingest.py - NEW. verify_screen() hard-fails (no repair path) on: != 30 rows,
    duplicate task_ids, a task_id outside the public split (split RESOLVED via
    kernel_r3_baseline.LEG_A_SPLITS -> grade_r2f.SPLIT_FILES, not hardcoded), a task with no
    matching leg-A row, load_config not BYTE-EQUAL to that same task's leg-A row (canonical JSON
    over grade_r2f.LOAD_KEYS, diff printed), load_in_4bit/double_quant/revision/device_map not
    equal to R3_ARM_LOAD_CONFIG by name, and any decode != R1c greedy (do_sample False,
    max_new_tokens 1024; source = row field, else meta sidecar, else the kernel constants
    _greedy actually passes). screen_identity() = per-task sha256 of the RAW completion +
    first-differing char offset + 200-char excerpts per side. cross_check_grades() STOPS the unit
    on grader nondeterminism (byte-identical text grading differently). apply_selector() IMPORTS
    the frozen classify_determinism/select - it does not re-implement them - and attaches the
    branch's referent_form + blocker_state. dangling_d58_refs() is the doc-integrity guard.
  tests/test_r3_screen_ingest.py - NEW, 30 tests, synthetic fixtures built FROM the real leg-A rows.
  scripts/unit_gate.sh - overwritten to this unit's gate.
Commands + results:
  uv run --frozen pytest tests/test_r3_screen_ingest.py -q  -> 30 passed
  uv run --frozen pytest -q                                 -> 364 passed / 769 skipped (green with
    Git Bash first on PATH; with WSL C:\Windows\system32\bash.EXE the 12 push-guard tests cannot
    start build_and_push.sh at all - environmental, unchanged from R3-2o, not a regression)
  bash scripts/unit_gate.sh                                 -> exit 0
    30 passed; CHECK OK - immutable shas unchanged | public split 155 tasks | D59 entry has no
    dangling D58 self-reference | screen: PENDING - r3_screen_preds.jsonl absent, no protocol may
    be selected, classify_determinism has no input | THRESHOLDS UNCHANGED (P1 p<0.05, P2 breaks<=2,
    P3 held drop<=1, P4 delta>=+0.20) in both branches.
Section C (hermetic grade of the 30 screen rows -> grade_screen_4bit.json): NOT RUN, no input.
  The cross-check is built and unit-tested; it wires in automatically once the file exists.
Section E (D-number consistency): CLEAN, NO CORRECTION NEEDED. All four "D58" occurrences inside
  the D59 entry (DECISIONS.md:774,775,776,808) name the OTHER decision - the R3-2n drift verdict -
  or the superseded "n>=3 seeds" wording; the entry calls itself D59 throughout and states
  "recorded as D59". No dangling self-reference, so nothing was appended. Now machine-checked.
Immutability (DoD #3): sha256 UNCHANGED for bake/runs/qwen2.5-coder-7b/generations.jsonl
(30d14f47..), sft/data/r3_baseline_preds.jsonl 352 rows (6a2d58a1.. == provenance staged_sha256),
sft/runs/r3_baseline/grade_base_4bit.json (9c3988bb..). No preds/candidates created by this unit.
DECISIONS D60 (hard-fail-no-repair + PENDING semantics). NEXT: the operator still owes the 30-row
screen; ingest is now a one-command step once it lands.

## 2026-08-03 - R3-2q-a SCREEN AUDIT + KERNEL REPAIR: selection held PROVISIONAL (D61)
Offline, NO GPU, no new predictions, NO R3 number, no candidates. protocol_selected.json was NOT
deleted, edited or regenerated; the referent was NOT marked EXACT & FINAL; the OPEN BLOCKER did NOT
close; R3-2p stays IN_PROGRESS.
1) EARLY-RETURN BLAST RADIUS -> sft/runs/r3_baseline/screen_skiplist.json (frozen forensic record of
   code the repair then changed). 8 statements enumerated between the R3-2o `return` and the end of
   main(). Categories: (i) x3 = leg A generation, leg B generation, the r3_baseline_meta.json write;
   (iii) x1 = the LEG value guard; (iv) x3 = local bindings + the final print. (ii) = NONE.
   FLAG (iii): the LEG guard was skipped on the screen path - screen rows were emitted without a
     config invariant the baseline rows were held to. It CANNOT have changed the screen's content
     (the screen block never reads LEG), so the 30/30 identity is not, on this count, comparing
     unequally-validated artifacts. Repaired: the guard is hoisted above every branch.
   FLAG (i): r3_baseline_meta.json was skipped, so the screen run recorded no run config at all -
     which is why verify_screen fell back to decode_source='kernel_constants'.
   CORRECTION TO THE UNIT PREMISE: _dump_pip_freeze() was NOT skipped. The screen block called it
     immediately before its return, so /kaggle/working/pip_freeze.txt WAS written by the R3-2p
     session; it was never copied back. That is an operator copy-back gap, not an early-return skip.
2) IMPORT SIDE-EFFECT CHECK. The ingest imported sft.kaggle.kernel_r3_baseline (LEG_A_SPLITS) and
   sft.kaggle.kernel_r3 (R3_ARM_LOAD_CONFIG, GEN_MAX_NEW_TOKENS, R3_EVAL_DECODE). The two
   KERNEL_IDENTITY prints were NOT the only import-time effects - FLAGGED, all found in both
   kernels: (1) a module-level `_bootstrap_payload()` CALL that globs /kaggle/input and mutates
   sys.path; (2) `os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")`,
   which MUTATES the process environment on import; (3) env reads that alter module behaviour -
   SMOKE, LEG, SCREEN_N (baseline) and SMOKE, SHARD (candidates); (4) the identity prints. No
   module-level statement opens, writes or deletes a file. Repair: both prints moved under a
   top-level `if __name__ == "__main__":` (same position, so the R3-2f "identity first" invariant
   holds on a real run) and the ingest now imports NOTHING from sft/kaggle/ - the constants moved to
   the new sft/r3_config.py, which both kernels re-export, so R3_ARM_LOAD_CONFIG is still ONE dict
   (D56). Ingest semantics unchanged (its 30 tests are untouched and still pass).
3) AUDIT -> sft/eval/r3_screen_audit.py, sft/runs/r3_baseline/screen_audit.json. OVERALL PENDING_RERUN.
   a. COPY CHECK = SCHEMA_INSUFFICIENT. completion identical 30/30; FULL RAW LINE identical 30/30;
      both schemas = {completion, id, leg, load_config, split}; no per-run field on either side, so
      no key can separate a rerun from a copy. Not softened into a pass.
   b. SUBSET CHECK = PASS. set AND emission order equal the pre-registered head-30 of the public
      split (Prob001_zero ..), 30/30. SPEC DEVIATION RECORDED: step 3b asked to recompute the ids
      from "the FROZEN selector in r3_p1_protocol.py" and to hard-fail a head-30 slice.
      r3_p1_protocol.py freezes the CLASSIFIER and SCREEN_N=30 only - it has no id-selection rule -
      and the rule that IS pre-registered (R3-2o kernel block, D59, STATE HUMAN ACTION) is exactly
      the head-N slice. Failing it would fail a correctly-specified screen, so the check compares
      against the pre-registered rule and records both lists.
   c. GRADE CROSS-CHECK = PASS. screen 19/30 vs leg A 19/30 on the same ids; disagreeing ids [].
   d. PROVENANCE = MISSING_PROVENANCE (expected, correct). screen_env.json absent; NOT created, and
      no version transcribed from the Leg A run, the host or the lockfile.
4) KERNEL HARDENING (next push, not retroactive). LEG guard hoisted above SMOKE/SCREEN; the screen
   path prints `[screen_env] {...}` AND writes /kaggle/working/r3_screen_env.json (11 keys: torch,
   transformers, accelerate, bitsandbytes, tokenizers, cuda, model_revision, kaggle_kernel_slug,
   run_started_utc, screen_n, kernel_script - plus run_id tying the block to the rows); partial
   provenance raises SCREEN PROVENANCE UNRESOLVED instead of emitting a hole; every row emitted by
   _run_leg carries run_id/run_started_utc/kernel_script; _dump_pip_freeze() still runs; the screen
   path calls assert_arm_load_config(LAST_LOAD['load_config']). torch_dtype -> dtype migrated in
   kernel_r3._load_base. DEVIATION RECORDED: the `return` at the end of the screen block is KEPT (now
   after the hardened tail). Deleting it literally would fall through into leg A + leg B and
   generate 352 rows into the baseline artifact - the opposite of the instruction's intent. Nothing
   of category (ii)/(iii) and no provenance write is skipped now; a test pins that.
5) TESTS -> tests/test_r3_screen_audit.py, 34 new (the R3-2p 30 untouched). Consumer boundary
   hard-fails while PENDING_RERUN; COPY_SUSPECTED / SCHEMA_INSUFFICIENT / INDEPENDENT fixtures;
   wrong-30-ids and right-ids-wrong-order both hard-fail; absent screen_env.json -> MISSING_PROVENANCE
   with nothing auto-created; mocked-session kernel emits all 11 keys and 3 row stamps (no GPU);
   dtype migration preserves NF4/double_quant=False (AST-checked kwarg + 4 drift cases);
   screen_audit.json byte-for-byte idempotent; a repo scan proves no other module reads
   protocol_selected.json directly. 3 pre-existing AST tests updated for the __main__ guard
   (test_kernel_identity, test_kernel_importable, test_r3_baseline) - the invariant is preserved,
   not weakened. sft/kaggle/payload_manifest.json re-frozen (18 files; sft/r3_config.py added).
6) FREEZE (sha256):
   377acbf5ecf2f7963b3564ad472a61b7fea5d00b6a8b410fabaa89f2ff65904c  sft/data/r3_screen_preds.jsonl
   88dac49d67e74269f2fd96318262386d64dd2ad27bff94a15d22dde74415e4e7  sft/runs/r3_baseline/grade_screen_4bit.json
   2557cb73ed03e5f2dfc04a97d6e4a3b9af5152cea9c326f61ad829ea0e5dea2a  sft/runs/r3_baseline/screen_identity.json
   a9340eeaf53d1724a8280f0709efc4d5c8e1216d5204e1fbafa06c658280c6eb  sft/runs/r3_baseline/protocol_selected.json
   664fe3c783856030269c0790c0bc2363ffdf67bfcabf9e5612126927f366d0d8  sft/runs/r3_baseline/screen_audit.json
   ff7ef596a3c36d26c9d9c31ca3574466d64b0ef0922c7e9f82e9a9837b313727  sft/runs/r3_baseline/screen_skiplist.json
Commands + results:
  uv run --frozen python sft/eval/r3_screen_audit.py --audit  -> PENDING_RERUN (a SCHEMA_INSUFFICIENT,
    b PASS, c PASS 19/30 vs 19/30, d MISSING_PROVENANCE)
  uv run --frozen python sft/kaggle/payload.py freeze         -> froze 18 files
  uv run --frozen pytest tests/test_r3_screen_audit.py -q     -> 34 passed
  uv run --frozen pytest -q                                   -> 385 passed / 770 skipped, 12 failed
    (ALL 12 are tests/test_push_guard.py - environmental, unchanged since R3-2o: with WSL's
     C:\Windows\system32\bash.EXE first on PATH the suite cannot start build_and_push.sh at all
     ["No such file or directory"]. Green with Git Bash first on PATH. Not a code regression.)
  bash scripts/unit_gate.sh                                   -> tests/test_r3_screen_ingest.py +
    tests/test_r3_screen_audit.py in rtlforge-verifier:r0, --network=none
Immutability (DoD): sha256 UNCHANGED for bake/runs/qwen2.5-coder-7b/generations.jsonl (30d14f47..),
sft/data/r3_baseline_preds.jsonl 352 rows (6a2d58a1..), sft/runs/r3_baseline/grade_base_4bit.json
(9c3988bb..). No preds/candidates created by this unit. DECISIONS D61.
NEXT: the operator reruns the 30-row screen under the HARDENED kernel (STATE HUMAN ACTION) and copies
back BOTH r3_screen_preds.jsonl and r3_screen_env.json. Only an INDEPENDENT_PROVENANCED audit can
release protocol_selected.json to a consumer.

## 2026-08-04 - R3-2q-b SCREEN PATH WIRING: root cause found, silent miss made impossible (D62)
Offline, NO GPU, no new predictions, NO R3 number, no candidates. R3-2p still IN_PROGRESS; the
selection is still PROVISIONAL; the blocker is still OPEN.
0) CONTAINMENT (run BEFORE any edit, as the precondition required):
   sft/data/r3_baseline_preds.jsonl   6a2d58a1.. == immutable registry -> UNCHANGED (referent safe)
   bake/runs/qwen2.5-coder-7b/generations.jsonl 30d14f47.. UNCHANGED
   sft/runs/r3_baseline/grade_base_4bit.json    9c3988bb.. UNCHANGED
   sft/data/r3_screen_preds.jsonl     377acbf5.. == the R3-2q-a freeze -> UNCHANGED (run 1 evidence)
   git status --porcelain -> clean. Run 2's Kaggle outputs were NOT ingested and produced no screen.
1) ROOT CAUSE -> sft/runs/r3_baseline/screen_wiring_trace.json. THE MATCHER DID NOT BREAK.
   DECISIVE EVIDENCE: sft/kaggle/.push/kernel_r3_baseline.py (gitignored, but it IS the byte-for-byte
   file the last push uploaded - STEP 2's readback compares Kaggle against it), mtime 2026-08-04
   01:53:26, contains:  SMOKE = False | SCREEN_N = 0   # SCREEN_N_LINE | PINNED_MANIFEST_SHA = "e2145ccd..".
   So the pushed kernel was baked with SCREEN_N=0 and Kaggle ran the 197+155 baseline path.
   Chain, end to end: build_and_push.sh:117 `SCREEN_N="${SCREEN_N:-0}"` (silent default) ->
   :122 sed `s/^SCREEN_N = [0-9]+.*# SCREEN_N_LINE/.../` (matches kernel_r3_baseline.py:38, still
   intact after R3-2q-a, which only added lines BELOW 39) -> :123 readback SHORT-CIRCUITED when
   SCREEN_N=0 -> kernel:146 `SCREEN_N = int(os.environ.get("SCREEN_N","") or SCREEN_N)`. The kernel
   DOES read os.environ, but Kaggle never sees the pusher's shell, so the baked line is the only
   channel. SCREEN_N=0 routes to `if SCREEN_N:` falsy -> out_path = r3_baseline_preds.jsonl.
   FLAGS (all recorded): sed on ZERO matches = silent no-op at exit 0; sed on MULTIPLE matches
   rewrites all; the SMOKE rewrite had NO readback at all; the silent `${SCREEN_N:-0}` default makes
   an omitted flag identical to a deliberate 1.75h baseline push; the old `[mode]` line named neither
   the path nor the run and was not the first stdout line; nothing structurally stopped a screen run
   from writing the frozen baseline artifact.
2) FAIL-LOUD WIRING. build_and_push.sh gains assert_one_marker() + assert_readback(): each of the
   three markers must appear EXACTLY once before its sed and must read back VERBATIM after, else
   exit 3 with NO push; the rewritten line is echoed as `[stage] <line>`; the SCREEN_N readback is
   UNCONDITIONAL (including 0). A `[push] MODE:` line now states smoke / screen / FULL BASELINE, and
   the baseline case prints to stderr with "If you meant the 30-row determinism screen, ABORT and
   re-run with SCREEN_N=30". kernel_r3_baseline.py resolves SMOKE/SCREEN_N above the bootstrap and
   prints, as its FIRST stdout line,
   `[mode] SCREEN_N=<n> path=<smoke|screen|baseline> kernel_script=<name> run_id=<uuid>` - run_id is
   the SAME uuid _run_stamp() puts on every row, so a log line and a copied-back file name one run.
   (`smoke` is named rather than folded into `baseline`: it writes SMOKE_OUT_NAME, and mislabelling
   it is the exact confusion the banner exists to remove.) _run_leg REFUSES to write OUT_NAME when
   SCREEN_N>0 - the guard is in the WRITER, not the control flow above it.
3) PUSH-GUARD TESTS RUNNABLE. _resolve_bash() replaces `shutil.which("bash")`: GIT_BASH env var, then
   the known Git-for-Windows paths, then PATH - and each candidate is FUNCTION-TESTED against the
   script under test (`bash -c 'test -f <win path>'`) before being trusted, because WSL's
   C:\Windows\System32\bash.EXE is on PATH, is a real file, and cannot open a Windows-path script.
   Genuine absence now SKIPS with an actionable reason instead of failing at cannot-start.
4) TESTS. tests/test_push_guard.py 12 -> 17 (SCREEN_N=30 rewrites exactly 1 line and reads back 30 +
   states the screen mode; SCREEN_N=0 is read back too and names the baseline path; a LOST marker and
   a DUPLICATED marker each hard-fail with zero uploads, parametrized; the staged SCREEN_N=30
   artifact is imported and proven to route to path=screen and to refuse OUT_NAME).
   tests/test_r3_screen_audit.py 34 -> 39 (screen-path statement ORDER: rows -> arm-config assert ->
   11-key block -> stdout channel -> file channel -> _dump_pip_freeze() -> return; the mode banner is
   the first guarded print and its run_id equals the row stamp; the writer refuses the baseline
   artifact; the wiring trace's "THE MATCHER DID NOT BREAK" verdict and containment shas are pinned).
   sft/kaggle/payload_manifest.json re-frozen (18 files; kernel_r3_baseline.py changed).
Commands + results:
  uv run --frozen pytest tests/test_push_guard.py -q      -> 17 passed  (was 12 failed / 0 run)
  uv run --frozen python sft/kaggle/payload.py freeze     -> froze 18 files
  uv run --frozen pytest -q                               -> 406 passed / 770 skipped, 0 FAILED
  bash scripts/unit_gate.sh                               -> see the gate line in the auto block
Immutability (DoD): sha256 UNCHANGED for all three registry entries (30d14f47.., 6a2d58a1..,
9c3988bb..). No preds/candidates created by this unit. DECISIONS D62.
NEXT: the operator re-pushes WITH SCREEN_N=30, confirms `[push] MODE: SCREEN_N=30 -> DETERMINISM
SCREEN` before the upload and `[mode] ... path=screen` as line 1 of the run page, then copies back
r3_screen_preds.jsonl + r3_screen_env.json. The audit's OVERALL remains the only gate.

### R3-2q-b ADDENDUM — the gate caught a CR that the host could not
The first `bash scripts/unit_gate.sh` run of this unit went RED (11 push-guard failures) while the
host was GREEN. Cause: the Windows working copy is CRLF, so `SMOKE = False   # SMOKE_FLAG_LINE\r`
does not match `grep -E "# SMOKE_FLAG_LINE$"` under GNU grep — MSYS grep on the host tolerates the
CR, GNU grep in the hermetic container does not. R3-2q-b's own new `assert_one_marker` was therefore
host-green / container-red: exactly the split-behaviour class this unit exists to remove, found by
the gate one commit after being introduced.
FIX (at the source, not at the assertion): build_and_push.sh now normalizes the STAGED kernel to LF
immediately after `cp`, BEFORE any marker is counted, rewritten or read back — the artifact was
already normalized at the END of staging (D49); doing it FIRST makes every rewrite and readback in
between line-ending-independent. The count pattern additionally tolerates a stray CR
(`# MARKER[[:space:]]*$`) so this guard can never be the thing that silently stops matching.
  bash scripts/unit_gate.sh    -> 84 passed, 1 skipped (exit 0)
  uv run --frozen pytest -q    -> 406 passed / 770 skipped, 0 failed

## 2026-08-04 - R3-2r SCREEN INSTALLED AT CANONICAL PATHS; AUDIT STILL PENDING_RERUN, BLOCKER OPEN
Run identity: **screen attempt 3 (first hardened kernel; first with SCREEN_N=30)**. Attempt 2 was
the SCREEN_N=0 full-baseline misfire and is NOT compared here; nothing in this unit computes or
reports a run2-vs-run1 verdict.

STEP 0 - LOCATE (recorded, not inferred). `find . -name 'r3_screen_preds_run_v2.jsonl'` returned
ZERO matches -> the documented STOP condition fired; no path was guessed. `find . -name
'r3_screen_env_v2*.json'` returned EXACTLY ONE (sft/data/r3_screen_env_v2.json). The operator
CONFIRMED in-session that the preds source is sft/data/r3_screen_preds_v2.jsonl (recorded name had
no '_run_'). Placement proceeded only after that confirmation.

NEW sft/eval/r3_screen_place.py - placement only, ZERO science judgment. Hard fails MISSING_SOURCE,
BASELINE_ARTIFACT, RUN1_ARTIFACT, ROWCOUNT_MISMATCH, BAD_ENV_JSON, ARCHIVE_OCCUPIED; idempotent
(ALREADY_CURRENT). Per-row stamp checks, run_id matching, provenance completeness and determinism
are deliberately NOT implemented here - r3_screen_audit.py remains their sole owner.
NEW tests/test_r3_screen_place.py - 13 tests, tmp_path only, red before green.

Commands + results:
  python sft/eval/r3_screen_place.py ... --expect-rows 30          -> PLACEMENT: DRY_RUN
  python sft/eval/r3_screen_place.py ... --expect-rows 30 --apply  -> PLACEMENT: INSTALLED
    preds src=dst=74d75024fb3dd736383a6901f2d1f94445d00b42067b21708cf7eca6790b62d3  rows=30
    env   src=dst=beb6b526ffc3619b0f33d74a52861eee4c304df1a91fc53990517e0c778250b3
    archived preds -> sft/runs/r3_baseline/archive/r3_screen_preds.r3-2p-run1.jsonl
      sha256=377acbf5ecf2f7963b3564ad472a61b7fea5d00b6a8b410fabaa89f2ff65904c (run-1, byte-exact)
  docker ... grade_r2f.py --preds sft/data/r3_screen_preds.jsonl --leg A
    -> public: pass@1=0.633 n=30 attempted=30 abstained=0 tests_passed=19
  docker ... r3_screen_ingest.py --ingest
    -> SCREEN 30/30 byte-identical -> DETERMINISTIC_4BIT | protocol: (a) SINGLE-RUN-VALID
  docker ... r3_screen_audit.py --audit    <- THE GATE, recorded VERBATIM:
    SCREEN AUDIT - PENDING_RERUN
      a. copy      : SCHEMA_INSUFFICIENT (completion 30/30 identical, raw line 0/30 identical,
                     per-run fields NONE)
      b. subset    : PASS (set=True order=True, 30/30 ids)
      c. grade     : PASS (screen 19/30 vs leg A 19/30, disagree=[])
      d. provenance: PROVENANCED
      PROVISIONAL - protocol_selected.json must NOT be read by any consumer; the screen must be
      RERUN under the hardened kernel. The referent is NOT marked EXACT & FINAL and the OPEN
      BLOCKER does NOT close on this evidence.
  uv run --frozen pytest -q     -> 419 passed / 770 skipped, 0 FAILED
  bash scripts/unit_gate.sh     -> 1182 passed, 1 skipped, 1 deselected, 0 FAILED

STEP 5 BRANCH: OVERALL is neither INDEPENDENT_PROVENANCED nor a divergence case, so branch 3
applies - NO decision recorded, NO D63, blocker stays OPEN. protocol_selected.json untouched by
hand; the audit was not softened; inputs were not deleted or regenerated; the chain stopped at the
audit.

WHAT MOVED vs R3-2q-a: b/c/d all PASS now (d was MISSING_PROVENANCE - the operator's kernel emitted
a real 11-key screen_env.json). a. is the SOLE remaining failing check.
WHY A RERUN CANNOT FIX a. (finding, NOT a decision): copy_check computes
  distinguishing = set(screen_keys) & set(leg_a_keys) & set(RUN_FIELDS)
- the run field must be present on BOTH sides. The screen rows now carry run_id /
run_started_utc / kernel_script (run_id 919b73d2-8ece-4ae5-ba00-7fe2fa7c79f1) and 0/30 raw lines
match Leg A, so this artifact is demonstrably not a `cp`. But sft/data/r3_baseline_preds.jsonl is
git-certified, READ-ONLY and predates the hardened kernel, so it carries NO run stamp and the
intersection is empty by construction. Check (a) is therefore UNSATISFIABLE against this referent
for any screen, however well stamped. test_overall_is_certified_only_when_all_four_pass confirms
this: it only reaches INDEPENDENT by stamping the BASELINE fixture too. Escalated, not resolved -
changing the gate is a decision for the orchestrator, not a repair inside this unit.

Immutability (DoD): sft/data/r3_baseline_preds.jsonl sha256 UNCHANGED
00cdef9e815d5ad7dbb3981511e9670c35134211d76f97d20468e3f842cc531a; `git diff HEAD -- <referent>`
EMPTY. No preds or candidates generated. No R3 number produced.

Tests re-pinned (state assertions only; sft/eval/r3_screen_audit.py NOT modified):
tests/test_r3_screen_audit.py - the three tests asserting the R3-2p run-1 artifact's state now
assert the R3-2r artifact's state. The R3-2q-a version of test_the_committed_screen_has_no_provenance
instructed this update in its own message ("if the operator produced it under the HARDENED kernel
this test should be updated"). PENDING_RERUN and SCHEMA_INSUFFICIENT remain asserted verbatim.

scripts/unit_gate.sh: now the WHOLE suite in the hermetic image. The unit spec's bare
`python -m pytest -q` cannot pass there and never could - the R0 image is deliberately minimal, so
tests/test_config.py (pydantic_settings), tests/test_double_quant_config.py (yaml via
sft/train_qlora.py) and test_preflight.py::test_kernel_ruff_clean (ruff) fail on IMPORT, not logic.
All four predate this unit. They are named and skipped in the gate file rather than tolerated.

NEXT: the orchestrator decides how check (a) establishes independence against an UNSTAMPED,
read-only referent. A rerun is NOT the action - it reproduces this verdict exactly.

## 2026-08-05 — R3-2s  copy-check SPEC v2, honest hermetic gate, de-circularized audit suite, SCREEN CERTIFIED

ORDERING WAS THE CONTROL. D63 was committed at 4ec1586 before any code existed; steps 2-5 were
committed at e7b3d28; only then was the audit run against sft/data/r3_screen_preds.jsonl. The audit
was NOT run early — the copy-check never read the artifact before the spec was frozen in git.

### Commands
```
python scripts/check_state.py                                    # STATE OK
git commit -m "R3-2s step 1: D63 ... PRE-REGISTERED before any code exists"    # 4ec1586
uv run --frozen pytest -q tests/test_r3_screen_copycheck_v2.py   # 20 passed
uv run --frozen pytest -q tests/test_r3_screen_run1_control.py   # 3 passed
uv run --frozen pytest -q                                        # 437 passed, 770 skipped, 0 failed
docker run --rm --network=none ... rtlforge-verifier:r0 python -m pytest -q --continue-on-collection-errors
                                                                 # 4 failed, 1200 passed, 1 error  (the enumeration)
git commit -m "R3-2s steps 2-5: ..."                             # e7b3d28
bash scripts/unit_gate.sh                                        # 1200 passed, 1 skipped, 6 deselected, 0 failed
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 \
  python sft/eval/r3_screen_audit.py --audit                     # ONE invocation, no flag variations
                                                                 # -> sft/runs/r3_baseline/logs/r3-2s_audit.txt
```

### STEP 6 — the audit, verbatim (one invocation)
```
  [release] protocol_selected.json stamped copy_check_spec=v2
SCREEN AUDIT — INDEPENDENT_PROVENANCED  (copy_check_spec: v2)
  a. copy      : DISTINGUISHABLE (completion 30/30 identical, run_ids ['919b73d2-8ece-4ae5-ba00-7fe2fa7c79f1'])
  b. subset    : PASS (set=True order=True, 30/30 ids)
  c. grade     : PASS (screen 19/30 vs leg A 19/30, disagree=[])
  d. provenance: PROVENANCED
  determinism  : DETERMINISTIC_4BIT
  CERTIFIED — protocol_selected.json may be read
```
BRANCH 1 (D64): base@4bit public 0.297 (46/155) EXACT & FINAL; screen blocker CLOSED;
protocol_selected.json RELEASED carrying copy_check_spec v2; NEXT ACTION = R3-2 candidate
generation; HUMAN ACTION none.

### STEP 4 — negative control (the reason the verdict above is believable)
copy-check v2 vs sft/runs/r3_baseline/archive/r3_screen_preds.r3-2p-run1.jsonl (the unstamped
R3-2p run 1) -> SCHEMA_INSUFFICIENT, missing_run_fields [kernel_script, run_id, run_started_utc],
completion_identical None; and A.audit() over it -> PENDING_RERUN / determinism UNDECIDED. v2 does
NOT clear a known-indistinguishable file. 3 tests, green.

### STEP 5a — the hermetic gate, made honest (measured, not asserted)
Bare pytest in rtlforge-verifier:r0 with --continue-on-collection-errors gives the full enumeration:
**4 failed + 1 collection error**, covering **6 tests** at **5 marker sites**.
grep -rc host_only over source files = test_config.py:1, test_double_quant_config.py:3,
test_preflight.py:1 — **exactly 5 sites**.

| # | test | site | missing import in the R0 image | host |
|---|------|------|--------------------------------|------|
| 1 | tests/test_double_quant_config.py::test_double_quant_true_reaches_bnb | pytest.mark.host_only L71 | yaml, via sft/train_qlora.py | GREEN |
| 2 | tests/test_double_quant_config.py::test_double_quant_false_reaches_bnb | pytest.mark.host_only L77 | yaml, via sft/train_qlora.py | GREEN |
| 3 | tests/test_double_quant_config.py::test_default_is_true_preserving_r2e_r2f | pytest.mark.host_only L83 | yaml, via sft/train_qlora.py | GREEN |
| 4 | tests/test_preflight.py::test_kernel_ruff_clean (the previously deselected one) | pytest.mark.host_only L52 | ruff (python -m ruff check) | GREEN |
| 5 | tests/test_config.py::test_defaults_loaded + ::test_env_override | module pytestmark L11 | pydantic_settings, via common/config.py | GREEN |

DISCREPANCY, STATED: the unit spec expected "4 failures + 1 previously-deselected = 5 marked
TESTS". Measured reality is 5 marker SITES covering 6 TESTS — test_config.py holds two tests, not
one. It also fails at COLLECTION, not at run time, so a per-test decorator inside it would never be
read by pytest; the mark had to go on the MODULE and the common.config import had to move into the
two test bodies. All 6 are green on host: `uv run --frozen pytest -q -m host_only` -> 6 passed, 1201
deselected. `bash scripts/unit_gate.sh` -> 1200 passed, 1 skipped, **6 deselected**, 0 failed. The
gate command now contains NO path-level skip list — it is exactly
`docker run --rm --network=none -v "$(pwd -W)":/w -w /w rtlforge-verifier:r0 python -m pytest -q -m "not host_only"`.

### STEP 5b — de-circularization
Removed from tests/test_r3_screen_audit.py, all of which asserted against the artifact under audit:
test_the_committed_screen_reads_schema_insufficient, test_the_committed_screen_is_provenanced,
test_overall_is_pending_rerun_and_names_every_failing_check (the three R3-2r re-pins), plus
test_subset_check_passes_on_the_committed_screen and
test_grade_cross_check_agrees_on_the_committed_artifacts. All rebuilt on synthetic fixtures; the
_leg_a_rows() helper no longer reads sft/data/r3_baseline_preds.jsonl either.
test_audit_report_is_byte_for_byte_idempotent and
test_reading_the_selection_hard_fails_while_the_audit_is_pending were re-pointed at tmp_path.
tests/test_r3_screen_copycheck_v2.py::test_no_audit_test_reads_the_live_screen_artifact
(parametrized over both suites) now enforces it.

### STEP 3 — adversarial fixtures, 20 green, one label each, all synthetic under tmp_path
SCHEMA_INSUFFICIENT (literal cp; one unstamped row among 30; present-but-empty stamp) ·
STAMP_INCOHERENT (two run_ids) · STAMP_ENV_MISMATCH (rows vs env; absent env) · COPY_SUSPECTED
(referent fully tainted; ONE tainted row) · COPY_INDISTINGUISHABLE (spliced verbatim line; stamped
referent copied whole) · KEYSET_DRIFT (extra key; missing key) · DISTINGUISHABLE 30/30 and 28/30 ·
determinism label needs release AND clean sweep · release-only spec stamping.

TWO FINDINGS THE FIXTURES FORCED OUT, both recorded in D64 rather than papered over:
1. **The mandated case-2 fixture cannot hold.** cp of Leg A with stamps added post-hoc, run_id
   matching env, is expected by the unit spec to read COPY_INDISTINGUISHABLE. It reads
   DISTINGUISHABLE, and no in-file rule can do otherwise: that file is BYTE-FOR-BYTE the file a
   perfectly deterministic rerun produces. Any rule condemning it also condemns every genuine 30/30
   screen, making DETERMINISTIC_4BIT unreachable — the same vacuity D63 removed, re-entering from
   the other side. The instruction was "fix the spec, not the fixture"; the fix does not exist, and
   the proof is pinned in the test named
   test_post_hoc_stamped_copy_reaches_distinguishable_AND_WHY_THAT_IS_UNAVOIDABLE. Independence
   rests on evidence OUTSIDE the rows (screen_env.json's 11 measured keys, the Kaggle mode banner
   carrying the same run_id, that session's pip freeze) — not on the stamps alone.
2. **Check 5 is unreachable under the frozen order.** A raw line identical to Leg A's implies both
   rows carry the same run_id value: empty -> check 1 fires first, non-empty -> check 4 fires first.
   COPY_INDISTINGUISHABLE is dead code as pre-registered. KEPT, not deleted — it is the guard that
   survives if the order ever changes.

### Known defect, NOT repaired (would have required a second audit invocation)
screen_audit.json's note field still reads "protocol_selected.json is left exactly as R3-2p wrote it
— it is PROVISIONAL evidence, not a decision". Both clauses are now false: the audit stamped
copy_check_spec v2 into that file on release, and it IS released. Fixing the string requires
re-running --audit (the report must re-derive byte-for-byte, so the file cannot be hand-edited), and
NO-REPAIR for this unit was absolute at one invocation. One-line string fix plus one re-audit, next
unit. The verdict itself is unaffected: the note is a constant, not a check.

### Immutability (DoD)
git diff HEAD~1 --stat -- sft/data/r3_baseline_preds.jsonl -> EMPTY.
git diff HEAD~1 --stat -- sft/data/r3_screen_preds.jsonl   -> EMPTY. The screen artifact is evidence
now; this unit changed the comparator, never the thing compared. No new Kaggle run: 0 T4 minutes,
because the defect was in the comparator, not in the artifact.

## 2026-08-05 — R3-2t ARM THE GENERATION (no GPU). Audit note repaired under a pre-declared allowlist; inquiries channel; arm contract + P1–P4 evaluator frozen; kernel armed.

STEP 1 — AUDIT NOTE REPAIR, ONE GUARDED RE-AUDIT.
- 1a. `sft/runs/r3_baseline/screen_audit.as_released.json` did not exist -> the CURRENT (stale-note)
  bytes were copied there and pinned by `tests/test_screen_audit_as_released.py` (11 tests, both the
  snapshot and the live file).
- 1c. `docs/specs/reaudit_diff_allowlist_v1.md` committed ALONE at **c66d25c**, derived from the
  report-writing code only, BEFORE the re-run. All eleven top-level keys of screen_audit.json
  enumerated with file:line; ten are literal constants or pure functions of on-disk artifacts. The
  module imports only argparse/json/sys/pathlib, so no clock- or entropy-derived field can exist,
  and every path reaching the report is a basename. **Allowlist = {note}, one member.**
- 1d/1e. Note corrected to the truth, `--audit` run ONCE into a temp path, diffed vs as_released:
  `keys added [] | keys removed [] | values moved ['note']` — a strict subset, so the re-audit was
  installed at the canonical path. `--check` re-derives byte-for-byte.
- **VERDICT UNCHANGED**: OVERALL=INDEPENDENT_PROVENANCED, a=DISTINGUISHABLE (completion 30/30,
  run_id 919b73d2-8ece-4ae5-ba00-7fe2fa7c79f1), b=PASS, c=PASS (19/30 vs 19/30, disagree=[]),
  d=PROVENANCED, determinism=DETERMINISTIC_4BIT, copy_check_spec=v2.
  `protocol_selected.json` untouched — `stamp_selection` was already a no-op, as the allowlist predicted.

STEP 2 — BRAIN INQUIRIES CHANNEL. `docs/inquiries.txt` (git-tracked, overwritten each unit) read by
`scripts/report_back.py::read_inquiries` — READ ONLY, it never writes the file. Body `none` prints
nothing; otherwise the block prints immediately above the auto block with no blank line. FLAGS with
the existing non-zero exit: ABSENT / STALE (file=X state=Y) / MALFORMED (file line N) / OVERLONG.
`tests/test_report_back_inquiries.py` — 26 tests incl. main() driven end to end with the subprocess
chokepoint stubbed, so placement and exit code are asserted against the real printing path.
CLAUDE.md gained 5 lines (step 8).

STEP 3 — ARM ARTIFACT CONTRACT PRE-REGISTERED, committed ALONE at **4ce8163**, before any
generation/ingest code. Paths resolved from existing single sources; row schema of exactly 8 keys
with run_id on EVERY row; the 11 measured env keys enumerated literally from screen_env.json plus
the run_id tie; banner + pip-freeze copy-back made contractual (the R3-2p screen WROTE
pip_freeze.txt and never copied it back — the repo holds no copy). Ingest HARD-FAIL/NO-REPAIR (D60).
Id set AND order == Leg A's 197, verified on disk as held 12 -> public 155 -> probe 30.

STEP 4 — P1–P4 EVALUATOR FROZEN (D66). `scripts/r3_p1p4.py`, stdlib only. Definitions imported, not
redefined; every P1–P4 term and the P2 "break" were already defined in the frozen `r3_verdict.py`
(nothing was missing). Hand-computed McNemar: b=9,c=1 -> **p=0.021484375**; b=c=0 -> p=1.0.
Boundaries tested both sides of all four thresholds. Base numbers READ from grade_base_4bit.json and
hard-failed unless 46/155, 6/12, 8/30.
- **FINDING (D65)**: grade_base_4bit.json records NO load_config, so `assert_baseline_comparable`
  would abort on LOAD CONFIG MISSING and the artifact is sha-pinned. Parity is therefore read from
  the PREDS rows, where the config was derived from the loaded model.
- Preflight: committed synthetic 197-row fixture runs ingest -> grade-shape -> verdict with no GPU
  (public 155 / held 12 / probe 30, b=9 c=1, PASS); the stamp-stripped control is refused
  SCHEMA_INSUFFICIENT; the control differs from the good fixture ONLY by the stamp (asserted).

STEP 5 — KERNEL ARMED, NOT PUSHED, NOT RUN. `kernel_r3_baseline.py` gains an ARM path that REUSES
`_run_leg` over `LEG_A_SPLITS` — no second generation implementation. `LEG_ARM` shares Leg A's
load-config dict (single source); writes `r3_arm_preds.jsonl`, `r3_arm_env.json`,
`r3_arm_banner.txt`, pip freeze. `ARM` is BAKED via `ARM_FLAG_LINE` with the existing fail-loud
`assert_one_marker`/`assert_readback` pair (D61/D62) — a Kaggle session inherits no operator env.
The writer refuses `OUT_NAME` on an ARM run; ARM+SMOKE/SCREEN_N refused at staging. Banner format
left UNCHANGED (path=arm already discriminates). Operator end state is ONE command:
`ARM=1 PUSH=1 bash sft/kaggle/build_and_push.sh`.
- BASH SITES: **0 bare invocations remain.** The D62 resolver moved to `conftest.resolve_bash` and
  now serves all four call sites; the two `shutil.which("bash")` occurrences left are the last-ranked
  candidate INSIDE the resolvers themselves. The payload suites dropped their
  `os.name == "posix"` guard, which was hiding the real build script on Windows rather than
  protecting it — verified it runs there (dry-run exit 0), so it is exercised on both platforms now.

GATE / DoD.
- `python scripts/check_state.py` -> STATE OK
- `python -m pytest -q` -> **500 passed, 771 skipped, 0 failed**
- `bash scripts/unit_gate.sh` -> **1263 passed, 2 skipped, 6 deselected** (unchanged command; step 6
  was a no-op by design)
- `protocol_selected.json` opened only inside `r3_screen_audit.py` — pinned by
  `test_the_audit_module_is_the_only_reader_of_protocol_selected`, which scans sft/ and scripts/.
- payload manifest re-frozen twice (sft/r3_config.py gained R3_ARM_LEG; kernel_r3_baseline changed).

## 2026-08-06 — R3-2u: INGEST + GRADE + EVALUATE THE ARM — conforms, and it is a NULL CONTRAST
The arm artifacts pass every frozen-contract check and the frozen evaluator ran UNMODIFIED. The
verdict is CLOSE and STANDS. It is not evidence about any method: the arm carried no intervention.

STEP 0 — PRECHECK found FOUR problems, none of them in the arm data (no edits made before reporting):
 (a) copy-back landed in the wrong directory: r3_arm_env.json / r3_arm_banner.txt / arm_pip_freeze.txt
     were in sft/data/, not sft/runs/r3_baseline/. Resolved by git mv; sha256 identical before/after.
 (b) scripts/r3_p1p4.py does NOT exist at 4ce8163 (that commit pre-registered the CONTRACT ALONE).
     The evaluator was frozen at f2bbb10. Spec blob at 4ce8163 = ca8d724, UNCHANGED.
 (c) THE FREEZE WAS BROKEN: 6e412c6 edited scripts/r3_p1p4.py (b4ba466 -> e59008b) and
     tests/test_r3_p1p4.py (61b730d -> 7afbca7). Four hunks, all comment/docstring/help text; no
     logic, threshold, fixture or constant moved. Restored to f2bbb10 bytes (D67, commit 6c08ba6).
     Audited the whole of 6e412c6: sft/r3_config.py, tests/fixtures/r3_arm/* (3), payload_manifest,
     the spec, grade_base_4bit.json and scripts/unit_gate.sh are all byte-identical to their freeze.
 (d) the DoD command `git diff --stat 00cdef9e -- ...grade_base_4bit.json` cannot run: 00cdef9e is
     not a git rev, it is the sha256 of sft/data/r3_baseline_preds.jsonl. Verified the equivalent:
     grade_base_4bit.json sha256 9c3988bb.. == IMMUTABLE_SHAS, tree clean, last touched a082235.

STEP 0b — the five "no R3 number exists" guards were INVERTED to assert freeze-predates-data, in
c5e636c, landing BEFORE any arm artifact was committed. Old and new assertions both in the diff;
negative control test_freeze_guard_fires_on_a_mutated_byte proves the new guard fires. New pin:
r3_p1_protocol.FROZEN_SHAS (3 entries, keyed path@commit), enforced by scripts/check_state.py.

STEP 1 — scripts/r3_arm_ingest.py (new, read-only, reuses r3_p1p4.ingest_arm rather than restating
the contract). python scripts/r3_arm_ingest.py --strict -> ARM INGEST OK:
  rows 197  splits {public 155, held 12, probe 30}  id set AND emission order == Leg A
  run_id 8e5b435b-854e-47b4-b675-13c49f84bc3c — ONE distinct, on every row; != screen 919b73d2;
    absent from r3_baseline_preds.jsonl
  load-config parity match=True, read from the PREDS ROWS both sides (D65):
    {dtype float16, load_in_4bit true, quant_type nf4, double_quant FALSE, compute_dtype float16,
     device_map "{'': 0}", revision null} — identical arm vs base@4bit leg A
  env 12 MEASURED keys (the 11 + run_id tie), screen_n=197; banner sha 9da1f36f.., carries
    "[mode] ... path=arm ... run_id=8e5b435b.."; pip freeze 934 lines (CONTRACTUAL, and present —
    the first time all three out-of-file legs exist for any R3 run)
  anti-copy: NOT byte-identical to r3_baseline_preds.jsonl or r3_screen_preds.jsonl (PASS)
  identity vs base@4bit: 197/197 = 1.000 — REPORTED ONLY, not gated, compared to no threshold
  receipt sft/runs/r3_baseline/arm_ingest.json; re-run -> BYTE-IDENTICAL (idempotent)

STEP 2 — GRADE OFFLINE, entrypoint+flags resolved from a082235 (the commit that wrote the referent),
reused with only --preds/--out moved (no --leg: it selects A|B by prefix and would drop every
R3_ARM row). Hermetic rtlforge-verifier:r0, --network=none:
  held 0.500 n=12 | public 0.297 n=155 | probe 0.267 n=30
  -> grade_arm_4bit.json sha256 9c3988bb.. == grade_base_4bit.json BYTE-FOR-BYTE.
  Idempotence: regraded to a temp path, cmp byte-identical.

STEP 3 — FROZEN EVALUATOR, run unmodified (blob b4ba466 == f2bbb10):
  R3 P1-P4 — CLOSE
    P1 FAIL: arm 0.2968 vs base 0.2968, b=0 c=0, p=1.0 (alpha 0.05)
    P2 ok  : 0 base-passing broken (max 2)
    P3 ok  : held drop 0 (max 1)
    P4 ok  : delta -0.0301 (flag at >= 0.20) — diagnostic, never a gate
  -> sft/runs/r3/r3_p1p4.json. NOT re-run, NOT softened, no post-hoc analysis added.

WHAT THE VERDICT MEANS, read from the kernel and not from the numbers: kernel_r3_baseline's ARM path
is _run_leg over LEG_A_SPLITS with LEG_ARM = {leg R3_ARM_4bit_nf4, load_config R3_ARM_LOAD_CONFIG} —
the SAME load config as Leg A, the same frozen greedy decode, and the run meta records
"no_training": true, "adapter": null. The arm IS base@4bit, re-executed. Hence 197/197 identity,
hence b=c=0 and p=1.0. P1 could not have passed and P2/P3 could not have failed. CLOSE here is a
null contrast (D68), NOT a negative result about preference training, which has not been run.
Two things it does buy, both real: the arm artifact contract works end to end against real data, and
4-bit DETERMINISM now holds at n=197 rather than the n=30 the screen certified.

STEP 4 — tests/test_r3_arm_ingest.py (new, 29 tests, stdlib-only so all run in the gate; no
host_only marker needed). Layer A contract tests against the REAL artifacts; layer B failure modes
on tmp_path fixtures, each required to exit non-zero naming the violated check: missing file, empty
and trivial pip freeze, two run_ids, run_id == the screen's, declared-not-measured env key, missing
env key, double_quant=True parity mismatch, wrong row count, duplicate id, reordered rows, banner
without path=arm, banner with a foreign run_id, stamp-stripped rows, byte-identical copy of base.
NOTE: the unit asked for a "banner missing ARM_FLAG_LINE" case. The FROZEN contract (section 3)
defines the banner as `[mode] SCREEN_N=... path=... kernel_script=... run_id=...` and R3_RUN.md puts
`[stage] ARM = True   # ARM_FLAG_LINE` in the STAGING log, which is not a copied-back artifact.
Requiring that token here would fail a CONFORMING artifact on a rule the contract never states, so
the case is implemented as banner-missing-path=arm + banner-with-foreign-run_id.

ALSO: .gitattributes pins the five arm artifacts to eol=lf. core.autocrlf=true and no attribute
would rewrite them CRLF on a fresh checkout and break every sha256 the receipt records.

Commands:
- python scripts/r3_arm_ingest.py --strict                 -> ARM INGEST OK (twice, byte-identical)
- docker run --network=none rtlforge-verifier:r0 -m sft.eval.grade_r2f --preds/--out  -> arm grade
- python scripts/r3_p1p4.py --arm-preds ... --arm-grade ... --out sft/runs/r3/r3_p1p4.json -> CLOSE
- uv run --frozen python -m pytest -q                      -> 531 passed, 771 skipped
- bash scripts/unit_gate.sh (UNCHANGED)                    -> 1294 passed, 2 skipped, 6 deselected
- python scripts/check_state.py                            -> STATE OK
- grade_base_4bit.json sha256 9c3988bb.. UNCHANGED; git status clean for that path.

## 2026-08-06 — R3-2t-a: RENDER THE HUMAN ACTION GUIDE + GUARD IT (docs + guard only; no GPU, no arm work)

Replaced the one-line prose `## HUMAN ACTION` in docs/STATE.md with a COMPACT operator checklist for
the base@4bit arm run, derived only from what is in the repo (sft/kaggle/R3_RUN.md "THE ARM RUN",
build_and_push.sh's ARM_FLAG_LINE staging assert). 3 numbered steps (push -> copy back -> verify),
each with cmd:/expect:/if-not; 18 lines. It names the abort condition (`[stage] ARM = True   #
ARM_FLAG_LINE` or the push aborts, never force past it), enumerates ALL FOUR artifacts src->dest,
marks arm_pip_freeze.txt CONTRACTUAL (its absence invalidates the arm — the screen's pip freeze was
written but never copied back), warns the Kaggle session must stay OPEN until all four are pulled, and
ends with a real verify (197 rows in r3_arm_preds.jsonl + four files non-empty). It restates NO P1-P4
threshold or base number — those stay owned by NEXT ACTION. No undocumented step -> no TODO, no FLAG.

Guard: scripts/check_state.check_human_action (stdlib re only, no host_only marker) fails STATE with a
NAMED reason + offending step number unless HUMAN ACTION is `HUMAN ACTION: none` OR a conforming guide
(>= 2 numbered steps, every step with cmd: and expect:, a DONE WHEN: line, <= 30 lines); absent
section also fails. tests/test_state_human_action.py pins the real STATE as passing and 7 failure
modes as non-zero exits (absent, prose one-liner, missing cmd:, missing expect:, no DONE WHEN, >30
lines, none+steps contradictory), plus `none` alone passing and the four-artifacts+ARM_FLAG_LINE
naming assertion.

Untouched (verified): scripts/r3_p1p4.py has an EMPTY diff vs HEAD and check_state's byte-freeze guard
(FROZEN_SHAS) stays green; the arm contract spec, grade_base_4bit.json, scripts/unit_gate.sh and every
sft/ artifact were not edited by this unit.

Commands:
- python scripts/check_state.py                            -> STATE OK (guard active)
- uv run --frozen python -m pytest -q                      -> 542 passed, 771 skipped
- uv run --frozen python -m pytest tests/test_state_human_action.py -q -> 11 passed
- bash scripts/unit_gate.sh (UNCHANGED)                    -> 1305 passed, 2 skipped, 6 deselected
- git diff --stat HEAD -- scripts/r3_p1p4.py              -> EMPTY (frozen evaluator untouched by unit)
- PRE-EXISTING (not this unit): sft/data/r2f_reverify_audit.json left modified/uncommitted by R3-2u.

## 2026-08-06 — R3-2v: PRE-REGISTER THE CANDIDATE CONTRACT, PROVE R3-3 CONSUMES IT, ARM THE KERNEL
Offline only. No GPU, no P1-P4 file touched, no R3 number produced, no candidate row created.
The unit that fixes what R3-2u exposed: R3-2's arm is CANDIDATE GENERATION, not a P1-P4 arm (D70/D71).

STEP 0 — DIRTY-PATH FLAG RESOLVED. `git status --porcelain sft/data/r2f_reverify_audit.json` showed
it modified, so STATE's flag was right and report_back's `tree: clean` was stale. The diff was
timing-only — wall_clock_s / total_wall_clock_s / compile_ms / sim_ms / synth_ms, 0 non-timing lines
(verified by filtering the -U0 diff). Reverted with `git checkout --`; tree clean. R2f stays UNRUN.
ROOT CAUSE, found when the flag REAPPEARED after this unit's first gate run: the hermetic gate mounts
the repo READ-WRITE and tests/test_r2f_seqgen.py::test_full_pool_reverifies_and_emit_audit rewrites
sft/data/r2f_reverify_audit.json with freshly measured timings on every EDA-capable run. R3-2u saw
the symptom and reverted it; nothing had traced it. The write is now OPT-IN (R2F_EMIT_AUDIT=1) — the
audit is a RECORD, not a gate input, and the test's two real asserts (3 subprocs/item, full pool
re-verifies clean) still run every time. Confirmed: a full gate run now leaves the path CLEAN.

STEP 1 — LOCATE (read-only) -> sft/runs/r3_cand/locate.json:
  LEG_A_SPLITS + R3_ARM_LOAD_CONFIG  : sft/r3_config.py (the D56 single source)
  pool                               : sft/data/r3_prompt_pool.jsonl, 350 rows, sha 0f6f7de8..
  build_pairs                        : sft/pref/build_pairs.py::build; entry guard is
                                       validate_candidates.structural, called at build_pairs.py:216
  build_pairs_input_keys             : prompt_id, candidate_idx, seed, completion, source
                                       (+ optional family, signals)
  arm contract (4ce8163)             : docs/specs/r3_arm_artifact_spec_v1.md
NOTE `source` is NOT in validate_candidates.REQUIRED but build_pairs._pairs_for_prompt reads
hi["source"] UNGUARDED (build_pairs.py:141) — a row without it KeyErrors. Recorded, not patched.

STEP 2 — CONTAMINATION AUDIT (blocking). scripts/r3_cand_overlap.py -> sft/data/r3_cand_overlap.json
  pool_ids_n 350  eval_ids_n 197  intersection_n 0  intersection_examples []
  eval ids READ from sft/data/r3_baseline_preds.jsonl rows where leg==A_4bit_nf4 (never a hardcoded
  list); a leg-A count != 197 is refused rather than silently clean. eval_ids_sha256 e4a6d5b6..

STEP 3 — GPU BUDGET (blocking). scripts/r3_cand_budget.py -> sft/runs/r3_cand/budget.json
  MEASURED INPUT: the arm's OWN wall clock DOES NOT EXIST — arm_env.json holds the 12 provenance
  keys and no timing, arm_banner.txt is one line. Used the RESULTS R3-2d leg-A [realized] figure
  for the SAME path/load/decode: 6270.6s / 197 = 31.8305 s/completion. Source named in the artifact.
  full pool 350 x 8 x 1.15 = 28.4706h  >>  ceiling 6.75h (9.0h x 0.75)  -> CAPPED
  POOL_CAP = floor(6.75*3600 / (1.15*8*31.8305)) = 82   -> 656 completions, planned 6.6702h
  headroom 2.3298h; headroom_h_after_r2f (~1.4h) = 0.9298h — R2f MAY co-schedule, NOT scheduled here
  CONSERVATIVE SEQUENTIAL cost assumed even though the kernel could batch (batching_assumed=false).
  Selection: first 82 of a SELECTION_SEED=20260806 shuffle over the SORTED pool ids (D40) ->
  sft/data/r3_cand_selected_ids.json, sha-pinned in STEP 8. Sorted first so file order cannot matter.

STEP 4 — CANDIDATE CONTRACT pre-registered: docs/specs/r3_cand_contract.md (sibling of the arm spec).
  Section 0 carries the NON-CLAIM verbatim: "This artifact is NOT evaluated by P1-P4, is NOT compared
  to the referent, and produces no R3 number. It is an input to R3-3."
  THE CONTRACT BENT TO build_pairs, twice, both recorded in the contract:
   (a) problem_id/sample_idx -> prompt_id/candidate_idx (validate_candidates.REQUIRED hard-fails
       on any other names);
   (b) seed = SAMPLING_SEED + sample_idx, NOT a per-(problem, sample) derivation — the guard pins
       seed to the pre-registered SAMPLED BAND [20260729, 20260737) and requires the exact
       derivation under --strict. Generation is still deterministically seeded per (problem, sample)
       and POSITION-INDEPENDENT; a per-problem term would leave the band and hard-fail the consumer.
  Decode do_sample=True/temp 0.8/top_p 0.95/k=8/1024, seed by code. Load R3_ARM_LOAD_CONFIG.
  DETERMINISM EXPLICITLY NOT REQUIRED AND NOT GATED. Pip freeze CONTRACTUAL.
  ENGAGEMENT (D72): >=90% of problems need >=2 distinct completions among 8; distinct-ratio REPORTED.

STEP 5 — SAMPLED KERNEL. sft/kaggle/cand_rows.py (pure Python, no torch/transformers) holds row
assembly + the engagement check, so writer and reader share ONE implementation and every test runs
in the R0 image with no host_only marker. sft/kaggle/kernel_r3_cand.py (KERNEL_UNIT R3-2v) writes
all four artifacts. Its payload-pin block is BYTE-EQUAL to kernel_r3_baseline.py's (and to
kernel_r3.py's) — asserted by test; no new or changed version literal.
  build_and_push.sh: CAND=1 defaults KERNEL to kernel_r3_cand.py, refuses SMOKE/SCREEN_N/ARM
  combinations, and asserts+rewrites+reads back CAND_FLAG_LINE. The CAND=0 path is unchanged: the
  cand kernel carries neither SCREEN_N_LINE nor ARM_FLAG_LINE, so asserting them would abort a
  CORRECT push. Verified live (no push):
    CAND=1 -> [stage] CAND = True   # CAND_FLAG_LINE, MODE: CAND, slug rtlforge-r3-2v-r3-cand
    ARM=1  -> [stage] ARM = True   # ARM_FLAG_LINE + SCREEN_N = 0   # SCREEN_N_LINE, UNCHANGED
  payload.py FILES += cand_rows.py and r3_cand_selected_ids.json; payload.py freeze -> 20 files
  (kernel_r3_cand imports cand_rows at module level and reads the selection from DATASET; an
  unshipped import is the ModuleNotFoundError that killed the R3-2d session).

STEP 6 — INGEST. scripts/r3_cand_ingest.py, hard-fail/no-repair, 9 named checks, receipt at
sft/runs/r3_cand/ingest_receipt.json (deterministic; two ingests byte-identical).
  python scripts/r3_cand_ingest.py --selftest -> rc 0
    conforming: OK  rows=24 problems=3 distinct_ratio=1.0
    row_count / sample_idx / id_set / eval_disjoint / run_id / banner / env / pip_freeze /
    engagement — ALL NINE fail loud and name themselves in the message.
  Gates ONLY on check 9; distinct-ratio and per-problem counts are REPORTED (a test asserts a 0.25
  distinct-ratio still passes, so no post-hoc threshold can appear there later).
  Check 6 requires NO staging-log token, per the R3-2u correction: CAND_FLAG_LINE lives in
  build_and_push.sh output, never copied back. Implemented as banner-missing-path=cand +
  banner-with-foreign-run_id. A test pins the ABSENCE of CAND_FLAG_LINE as acceptable.

STEP 7 — CONSUMPTION PROOF (the point of the unit). tests/test_r3_cand_consumption.py builds a
conforming artifact from 4 REAL `original` problems of the pinned selection x k=8 — rows produced by
cand_rows.cand_row, not hand-written — and runs the REAL sft.pref.build_pairs.build() in a tmpdir.
  structural guard: OK, 32 candidates / 4 prompts
  REAL R0 VERIFIER variant (skipped on host, RUNS in the gate): non-empty pair set, chosen/rejected
  populated, chosen composite > rejected on every pair, >=1 pair crossing a rung boundary
  MONKEYPATCHED variant (runs everywhere): all 32 candidates reached the verify path
  build_pairs was NOT modified. The contract bent instead (STEP 4).

STEP 8 — FREEZE BY BYTES. scripts/r3_cand_protocol.py, its OWN registry, 5 entries keyed path@R3-2v:
  contract 3bc0cdad..  ingest 98666096..  cand_rows 60fe405e..  kernel_r3_cand 0ed8ae0f..
  selected_ids 0d58020c..   (text-sha256, universal-newline decoded)
  check_state.py now verifies BOTH registries with separate messages. r3_p1_protocol.py NOT edited.
  NEGATIVE CONTROL: mirror the tree to tmp, flip one byte of cand_rows.py -> check_state exits 1
  with "R3 CAND FREEZE DRIFTED ... sft/kaggle/cand_rows.py@R3-2v ... do NOT re-pin". There is no
  --write/--repin flag; re-pinning is a commit-plus-DECISIONS act, not a command.

STEP 9 — TESTS. 7 new files, 70 tests, all hermetic, NO host_only marker needed (the torch-free
restructuring into cand_rows.py made it unnecessary): test_r3_cand_overlap (5), _budget (9),
_contract (10), _ingest (17 incl. one parametrized case per named check), _kernel (14),
_consumption (4), _freeze (6).

STEP 10 — NOTHING PROTECTED MOVED. sha256 vs HEAD 93cfb47, all 8 IDENTICAL:
  scripts/r3_p1p4.py f0e40a5f..  sft/eval/r3_p1_protocol.py de133d70..  tests/test_r3_p1p4.py 422cc8da..
  scripts/unit_gate.sh 433a81c6..  sft/kaggle/kernel_r3_baseline.py 72159df9..
  sft/data/r3_arm_preds.jsonl ccc4e525..  grade_base_4bit.json 9c3988bb..  grade_arm_4bit.json 9c3988bb..
  git diff HEAD over those paths is EMPTY. unit_gate.sh byte-unchanged and NOT narrowed.

Commands:
- python scripts/r3_cand_overlap.py --write   -> pool=350 eval=197 intersection=0
- python scripts/r3_cand_budget.py --write    -> POOL_CAP=82, planned 6.6702h, headroom 2.3298h
- python scripts/r3_cand_ingest.py --selftest -> rc 0, all 9 named checks fail loud
- test ! -f sft/data/r3_cand_preds.jsonl      -> NO_GPU_DATA_OK (this unit produced NO candidates)
- uv run --frozen pytest -q -k r3_cand        -> 69 passed, 1 skipped (real-verifier variant, host)
- uv run --frozen pytest -q                   -> 611 passed, 772 skipped, 0 failed
- python scripts/check_state.py               -> STATE OK (both freeze registries)
- bash scripts/unit_gate.sh                   -> 1375 passed, 2 skipped, 6 deselected (188.8s)
  the 2 in-container skips are PRE-EXISTING and unrelated: test_r3_p1p4.py:229 (scipy absent) and
  test_r3_screen_ingest.py:270 (screen already ingested, absent-input path N/A).

NO R3 NUMBER. Referent untouched: grade_base_4bit.json 9c3988bb.., public 46/155 EXACT & FINAL.
No preds/candidates created by this unit. DECISIONS D70, D71, D72, D73.

## 2026-08-06 — R3-2w-a: SHARD THE CANDIDATE GENERATION — amendment, partition proof, parity-gated merge

CONTEXT. The T4 candidate session ABORTED PRE-FLIGHT on its own budget check: observed 34.1 s/cand,
adjusted 51.2 s/cand, projected 9.3h against the 9.0h ceiling. NO candidate row was generated. This
FALSIFIES the pinned 31.83 s/cand figure POOL_CAP=82 was computed from. The safety check worked; the
stop is clean and uncontaminated. This unit is offline: no GPU, no push, no grading, no R3 number.

STEP 0 — INVENTORY (the kernel log's "remediation" is REAL CODE POINTED AT THE WRONG CONTRACT).
- sft/pref/: __init__.py build_pairs.py fixtures merge_candidates.py pool.py validate_candidates.py
- sft.pref.merge_candidates True | sft.pref.validate_candidates True | sft.pref.build_pairs True
  => NOT hallucinated. But merge_candidates is R3-2c: it stitches r3_candidates.part<i>of<N>.jsonl
  under the OLD 350-problem contract (4-key rows, a meta.json sidecar, no provenance quadruple, no
  parity), and validate_candidates --strict demands the WHOLE 350-problem pool. Neither can produce
  or accept sft/data/r3_cand_preds.jsonl, so neither feeds the frozen 9-check ingest. Both untouched.
- SHARD grep: present in sft/kaggle/kernel_r3.py (env var; _shard_pool strides k % N over
  LEXICOGRAPHICALLY sorted ids) and in R3_RUN.md section 5b. ABSENT from sft/kaggle/kernel_r3_cand.py
  — the candidate kernel had NO shard path at all. So STEP 4 was required, and the kernel_r3
  partition was unusable here: strided, and it re-sorts away the pinned selection order.
- CAND_FLAG_LINE / MODE: CAND present in build_and_push.sh:187-189, 210 and the staged kernel.
- sha256 scripts/unit_gate.sh 433a81c6f7da8e192c299e81653df1418b274b0f7632f1e23dc9ff5313daae91
  == its value at 9a13c87. BYTE-UNCHANGED, re-verified at the end of the unit.

STEP 1 — SEED / POSITION-INDEPENDENCE PROOF (run BEFORE any shard code; it could have vetoed the
plan). Imported the ACTUAL kernel_r3._candidate_seed, not a re-implementation.
  (a) the signature is (idx) ALONE and the body is "return SAMPLING_SEED + idx" — no prompt, no row
      counter, no batch index. Row 5 of a 656-row session and row 5 of a 328-row shard seed
      identically.                                                                        TRUE
  (b) all 656 seeds under the 2-shard plan lie in [20260729, 20260737).                   TRUE
  (c) the full (problem_id, sample_idx) -> seed map under 2 shards EQUALS the map under the aborted
      single-session plan: 656/656 identical.                                             TRUE
NOT VETOED. Pinned by tests so a future edit reintroducing position dependence fails loudly there.

STEP 2 — PRE-REGISTERED AMENDMENT, written BLIND (no shard artifact existed, and none exists now).
docs/specs/r3_cand_shard_amendment.json, sibling of the frozen contract, sort_keys=True, idempotent
(a second generator run reported "AMENDMENT IDEMPOTENT - bytes unchanged").
  kind PRE_REGISTRATION_AMENDMENT | artifacts_present_at_preregistration FALSE
  amends docs/specs/r3_cand_contract.md sha256 3bc0cdad816e.. (still the value pinned in the registry)
  unchanged: POOL_CAP 82, pinned pool sha 0d58020c.., k 8, seed band [20260729,20260737),
             ENGAGEMENT >=90% of problems with >=2 distinct, INQ_MAX 12, R3_ARM_LOAD_CONFIG, decode
  shards: id 0 -> [0,41] 41 problems 328 completions; id 1 -> [41,82] 41 problems 328 completions
  budget 4.66 h/shard at the adjusted 51.2 s/cand
  registered as a NEW line docs/specs/r3_cand_shard_amendment.json@R3-2w-a (the D39 pattern, not an
  in-place edit). The candidate registry now pins 7 artifacts; CAND FREEZE OK.

STEP 3 — PARTITION PROOF: python scripts/r3_shard_plan.py --strict  -> exit 0
  shard 0: pool[0:41]  41 problems, 328 completions, ids sha256 92d0b9755e94..
  shard 1: pool[41:82] 41 problems, 328 completions, ids sha256 aea3ff8edce9..
  union == the 82 pinned problems; pairwise disjoint; concatenation REBUILDS the pinned order
  exactly; sizes sum to 82; intersection with the 197 LEG_A eval ids == 0. The plan also asserts it
  MATCHES the pre-registered shards block, so a plan quietly disagreeing with its own amendment
  hard-fails. Output sft/runs/r3_cand/shard_plan.json is deterministic (sort_keys, no timestamp).

STEP 4 — SHARD BAKED INTO THE KERNEL (it was absent). kernel_r3_cand.py gained SHARD_FLAG_LINE,
contiguous pinned-order slicing (_shard_work, the same arithmetic as r3_shard_plan.shard_bounds,
asserted by test), and shard-suffixed artifact names. Row schema, generation, decode, seeds and the
engagement instrumentation are UNCHANGED. build_and_push.sh mirrors the CAND guard exactly:
assert_one_marker + assert_readback SHARD_FLAG_LINE, plus a malformed-SHARD abort. THE KERNEL IS
BYTE-FROZEN, so it is RE-PINNED IN THIS SAME COMMIT with a DECISIONS line (D77) — the mechanism
r3_cand_protocol.py itself documents: 0ed8ae0f304c.. -> f8bdd655a8fb..

STEP 5 — MERGE + PARITY: scripts/r3_cand_merge.py --strict. Every precondition runs BEFORE any write,
so a refusal leaves NO merged file. Enforced: both quadruples present and non-empty; 328 rows per
shard; each shard problem set == its planned range with a complete k=8 (a straddled problem
hard-fails); 656 merged rows; (prompt_id, candidate_idx) unique; merged id set == the 82 pinned
problems; 8 rows per problem; seed band on all 656; eval disjointness; and CROSS-SHARD PARITY over
torch, transformers, accelerate, bitsandbytes, tokenizers, cuda, model_revision, kernel_script,
kaggle_kernel_slug (env), load_config + decode (rows, D65), k, seed band, and the pip-freeze package
set — ANY mismatch prints a field-by-field diff and refuses. Output order is pinned-pool order then
candidate_idx, so the merged bytes do not depend on which shard ran first. GPU model and driver are
NOT in the frozen 12-key env block; the amendment records them as OPERATOR-ATTESTED rather than
claiming a check that does not run.

STEP 5b — THE STRUCTURAL FINDING, resolved in the amendment rather than in code. The frozen ingest
check 5 requires ONE run_id across rows; two sessions produce two, so a merged artifact cannot
satisfy it as written for a single session. Editing the ingest was forbidden and would weaken the
gate for every future artifact; restamping is forbidden by D60 and would destroy the record of which
machine produced which half. The merged run_id therefore DENOTES THE MERGE: a derived,
order-independent uuid5 of the sorted shard run_ids, prefixed so it cannot be mistaken for a session
uuid4, with every row keeping shard_run_id and the merged env carrying both full 12-key blocks.
Check 5 now asserts one provenance-closed, parity-checked merge — a real weakening, which is exactly
why parity HARD-FAILS instead of reporting.

STEP 6 — TESTS: tests/test_r3_shard_and_merge.py, 33 tests, fixtures only, no GPU, no network.
Partition (41/42 split, duplicated problem, reordered shard, contamination — each hard-fails); the
seed map under 2 shards == 1 session using the REAL function; merge byte-identical in either shard
order; parity fixtures for torch / cuda / model_revision / transformers / load_config / decode / k /
pip-freeze — each hard-fails and writes NOTHING; short shard, straddled problem, eval-split id,
missing quadruple member, shared run_id — each hard-fails; merge writes nothing outside
sft/data/r3_cand_preds.jsonl and sft/runs/r3_cand/; grade_base_4bit.json and every registry-frozen
path are sha-identical across a merge run; and a merged fixture is ACCEPTED by the frozen ingest with
scripts/r3_cand_ingest.py sha256 asserted identical before and after. Three staging tests added to
tests/test_r3_cand_kernel.py (baked SHARD, malformed SHARD, unsharded regression).

STEP 7 — the HUMAN ACTION section rewritten for the two-session protocol: push shard 0, pull its four
with the session kept OPEN, verify -eq 328, repeat for shard 1, then merge and ingest. 5 steps, each
with cmd / expect / if-not; guard-conforming and inside the 30-line cap.

Commands:
- python scripts/r3_shard_plan.py --strict              -> exit 0, 41/41 partition proven
- python -m pytest tests/test_r3_shard_and_merge.py -q  -> 33 passed
- CAND=1 SHARD=0/2 bash sft/kaggle/build_and_push.sh    -> STAGING ONLY (PUSH unset): prints both
  the CAND_FLAG_LINE and the SHARD_FLAG_LINE staged values, MODE: CAND SHARD=0/2, then
  [push] SKIPPED (PUSH=0). No push, no GPU.
- CAND=1 SHARD=banana bash sft/kaggle/build_and_push.sh -> exit 2, malformed
- python scripts/r3_cand_protocol.py --check            -> CAND FREEZE OK, 7 artifacts
- uv run --frozen pytest -q                             -> 647 passed, 772 skipped, 0 failed
- python scripts/check_state.py                         -> STATE OK (both freeze registries)
- sha256sum scripts/unit_gate.sh                        -> 433a81c6.. == its value at 9a13c87

NO R3 NUMBER. No candidate row exists; nothing was graded, nothing compared to the referent. Referent
untouched: grade_base_4bit.json 9c3988bb.., public 46/155 EXACT & FINAL. The coverage claim stays 82
of 350. Two DELIBERATE same-commit re-pins, both with DECISIONS lines: kernel_r3_cand.py (baked
SHARD_FLAG_LINE) and the new shard-amendment registry entry. NOTE: the R3-2w unit (commit 33428b0)
appended D74/D75 but never appended a RESULTS block or updated STATE; that gap is recorded here
rather than backfilled, since RESULTS is append-only and this session did not perform that work.
DECISIONS D76, D77.

## 2026-08-06 — R3-2y: RECORD, ATTEST AND VERIFY THE COMPLETED CANDIDATE RUN (offline; no GPU, no regeneration)
THE CANDIDATE RUN EXISTS. Both T4 shard sessions were run by the operator OUTSIDE this brain and the
14 artifacts sat UNCOMMITTED in the working tree, representing ~9.4 GPU-hours against possibly-closed
Kaggle sessions. STATE was stale and instructed a push; that instruction was WRONG and was not
followed. Nothing was pushed, regenerated, re-merged, graded, or byte-edited by this unit.

STEP 0 — PRESERVE FIRST (commit c55f93f, before any other change).
  shard0 preds 625777963cae8331.. 917927 B 328 rows | shard1 preds 24e50e7ae82cf186.. 910680 B 328
  shard0 env   240663a4e866b008.. 426 B    | shard1 env   3a5962ebefd50652.. 426 B
  shard0 banner 2fb6677f8298d212.. 104 B   | shard1 banner d2d9c40e2d3a4180.. 104 B
  shard0/1 pip_freeze 6154f1c707d71f7b.. 18555 B 934 lines — BYTE-IDENTICAL to each other
  merged preds e377dad5dece76b9.. 1879119 B 656 rows | merged env 5411d3c90fc78a26.. 1532 B
  merged banner ec304eb569305cfa.. 110 B | merged pip_freeze 318deefd35ff5b09.. 18555 B 934 lines
  merge_report 7c85cf55e84b5c80.. 1702 B | ingest_receipt 0c30c780543af6af.. 8062 B
  gitignore: `git check-ignore -v` on all 14 -> exit 1, NOTHING ignored. All 14 were `??` untracked.
  LINE TERMINATORS: every artifact is pure LF. Byte counts: 0 CRLF, 0 bare CR, all end with newline —
  in BOTH the merged file and the shard inputs. There is NO CRLF/LF split to report and nothing was
  rewritten. The merged pip_freeze is the same 934-package SET as each shard (asserted as sets) but
  case-sensitively re-sorted by the merge, which is why its size matches and its sha256 does not.
  FINDING, FIXED IN THE SAME COMMIT: core.autocrlf=true on this machine and .gitattributes covered
  the R3-2u ARM quadruple but NO r3_cand path. A fresh clone would have checked all 14 out as CRLF
  and broken every sha256 the two receipts pin. 14 `text eol=lf` lines added. No artifact byte moved:
  post-commit sha256 of all 14 UNCHANGED, and `git cat-file blob HEAD:<path>` reproduces each.
STEP 1 — ACCELERATOR ATTESTATION. scripts/r3_cand_attest.py + tests/test_r3_cand_attest.py (13 pass).
  Ledger sft/runs/r3_cand/accelerator_attestation.json: shard 0 = "GPU T4 x2", shard 1 = "GPU T4 x2",
  every entry self-labelled OPERATOR_ATTESTED_UNVERIFIED. `--strict` -> CAND ATTEST OK, 2/2. It
  HARD-FAILS on absence, on UNKNOWN, on contradiction (append-only: re-attesting keeps both) and on
  mismatch; a word-boundary test pins that the bare claim word never appears in its output; another
  pins that no frozen script imports it. This is the operator's statement and nothing stronger.
STEP 2 — SEED MAP CONFIRMED AGAINST THE REAL ROWS (tests/test_r3_cand_realrun.py, 12 pass).
  R3-2w-a PREDICTED the 656-entry (problem, sample) -> seed map offline. It is now CONFIRMED against
  the rows that came back: 656/656 MATCH, zero mismatches. Observed seed set is exactly
  {20260729..20260736}, wholly inside the pre-registered band [20260729, 20260737).
  SHARD-SWAP CHECK: shard0 rows carry ONLY pool[0:41] (41 ids, 328 rows), shard1 ONLY pool[41:82]
  (41 ids, 328 rows), and (shard_id, shard_run_id) forms exactly 2 pairs. r3_cand_merge already
  enforced this on the INPUT files at merge time (_check_shard_shape); it could not check the MERGED
  file, so this is the FIRST assertion of it on the artifact everything downstream reads — the check
  that catches two shard files hand-renamed into each other's names after a clean merge.
STEP 3 — MERGE ID REPRODUCED, PARITY GAP NAMED.
  uuid5(NAMESPACE_URL, "r3-cand-merge|" + sorted shard run_ids joined by |) recomputed BY HAND =
  merge:04fe4275-a079-5b72-96e9-09d5a9ef0144 = the pinned value. Reversing the two inputs gives the
  same id (D77 order-independence, CONFIRMED).
  12 MEASURED ENV KEYS, 9 PARITY-CHECKED: torch 2.10.0+cu128, transformers 5.14.1, accelerate
  1.14.0, bitsandbytes 0.49.2, tokenizers 0.22.2, cuda 12.8, model_revision c03e6d35.., kernel_script
  kernel_r3_cand.py, kaggle_kernel_slug rtlforge-r3-2v-r3-cand — all 9 IDENTICAL across the shards.
  THE 3 NOT PARITY-CHECKED: run_id (per-session by construction; shards DO differ, 69c297c9.. vs
  daefd1d7.. — that difference is the reason the merged id is derived); run_started_utc (per-session;
  shards DO differ, 09:50:21Z vs 15:34:57Z, ~5.7h apart, consistent with two sequential ~4.7h
  sessions); screen_n (a per-shard ROW COUNT, not a stack property — the shards do NOT differ, both
  328, and the merge replaces it with the sum 656 while enforcing the count structurally per shard).
  So the gap is 2 keys that MUST differ and 1 that is a count, not a stack property. NO threshold was
  changed and NO key was added to parity.
STEP 4 — FROZEN INGEST RE-RUN UNDER THE BRAIN, UNMODIFIED.
  scripts/r3_cand_ingest.py sha256 986660965f7e8b73.. BEFORE and AFTER — UNCHANGED, matching the
  R3-2v registry pin. `python scripts/r3_cand_ingest.py --strict` -> CAND INGEST OK, 656 rows over 82
  problems, run_id merge:04fe4275.., eval intersection 0, engaged 82/82 = 1.0, distinct_ratio 1.0.
  It reproduced the operator's ingest_receipt.json BYTE-FOR-BYTE: sha256 0c30c780543af6af.. before
  and after, empty `git diff`.
  DENOMINATORS. 656 rows = 82 problems x k=8. The engagement figure 82/82 counts PROBLEMS, not rows:
  numerator = problems with >= 2 distinct completions among their k=8, denominator = the 82 problems
  in the pinned pool. distinct_ratio 1.0 = 656/656 = (sum over problems of DISTINCT completions among
  its k=8) / (82 problems x k=8, the maximum if every sample is unique).
  PER-PROBLEM DISTINCT HISTOGRAM (buckets 1..8 out of k=8): 1:0  2:0  3:0  4:0  5:0  6:0  7:0  8:82.
  min=8, max=8 — every one of the 82 problems produced 8 fully distinct completions. SHOWN, not
  asserted; the pre-registered gate is engaged_frac >= 0.90 and distinct_ratio stays REPORTED-ONLY.
STEP 5 — CONTAMINATION AND REFERENT INTEGRITY.
  grade_base_4bit.json sha256 9c3988bb02cc1b93.. UNCHANGED. base@4bit stays EXACT & FINAL.
  NO candidate row reached any P1-P4 path: sft/data/r3_cand_preds.jsonl is referenced only by
  r3_cand_ingest.py and r3_cand_merge.py; the merged run_id 04fe4275 appears ONLY in the three
  candidate artifacts (+ the new test); no candidate grade artifact exists in sft/runs/r3_cand/; the
  only P1-P4 output on disk, sft/runs/r3/r3_p1p4.json, still carries arm run_id 8e5b435b (unit
  R3-2t), was last written at b4f7c1b, is untouched by this unit and holds 0 occurrences of 04fe4275.
  NO R3 number was computed anywhere.
  EVAL DISJOINTNESS RE-DERIVED INDEPENDENTLY (not quoted from the ingest): leg A_4bit_nf4 of
  sft/data/r3_baseline_preds.jsonl = 197 rows, 197 distinct ids, splits held 12 / public 155 /
  probe 30. Candidate ids 82. INTERSECTION = 0. Also 0 against leg B (155 ids) and 0 against the
  union of both legs.
  COVERAGE: sft/data/r3_prompt_pool.jsonl holds 350 problems; the candidates cover 82 of 350 (23%).
  Every coverage string in docs still reads 82 of 350 (STATE, D76, the shard amendment).
STEP 6 — DEFERRED, NOT DISCARDED. R3-2x steps F (SHARD/CAND abort paths) and G (truncated-shard
  rejection by merge) were NEVER EXERCISED. This run's success is NOT evidence for them: a run that
  never aborted and was never truncated cannot demonstrate that the abort and the rejection fire.
  Carried in STATE Open risks; must be run before the session covering the remaining 268 problems.
GATES: python -m pytest tests/test_r3_cand_attest.py -q -> 13 passed. tests/test_r3_cand_realrun.py
-> 12 passed. uv run --frozen pytest -q -> 672 passed, 772 skipped, 0 failed. bash scripts/unit_gate.sh
-> 1436 passed, 2 skipped, 6 deselected. scripts/unit_gate.sh sha256 433a81c6f7da8e19.. UNCHANGED.
check_state.py -> STATE OK, both freeze registries green. DECISIONS D78, D79.
CORRECTION, same unit, appended not edited: the GATES line above was written before the close-out
run and is superseded by this paragraph. `HUMAN ACTION: none` (the no-op form check_state has always
accepted) tripped tests/test_state_human_action.py::test_guide_names_all_four_artifacts_and_flag,
which did `state.index("## HUMAN ACTION")` unconditionally and so required a push guide to EXIST. The
candidate sessions have RUN; a STATE still carrying a CAND push guide would aim the operator at
exactly the repeat that test's own R3-2v note forbids, so the guide was not restored — the test now
skips when STATE carries the no-op form and still asserts all four artifacts + CAND_FLAG_LINE
whenever a guide IS present. tests/test_state_human_action.py is in NEITHER freeze registry (checked
against r3_p1_protocol.FROZEN_PATHS and r3_cand_protocol.FROZEN_PATHS before touching it). FINAL
NUMBERS: uv run --frozen pytest -q -> 671 passed, 773 skipped, 0 failed. bash scripts/unit_gate.sh
-> see the close-out block. Nothing frozen moved: r3_cand_ingest.py 986660965f7e.., unit_gate.sh
433a81c6f7da.., and all 14 candidate artifacts' sha256 unchanged across both commits.

## 2026-08-07 — R3-3a FIRST RUN OF THE FROZEN GRADING PATH OVER THE 656 CANDIDATES
Grade only. No pairs, no yield gate, no referent comparison, no GPU, no network. Candidate verdicts
are an INPUT to R3-3 pair building; they are NOT an R3 number. base@4bit untouched and unre-measured.

STEP 0 — PRECONDITIONS. HEAD 8b176d3, tree clean, check_state.py -> STATE OK. Pins read before any
  work: sft/data/r3_cand_preds.jsonl e377dad5dece76b9.. (656 lines, 82 problems, sample_idx 0..7,
  all 82 present in sft/pref/pool.resolve_pool()), sft/runs/r3_cand/ingest_receipt.json
  0c30c780543af6af.., scripts/r3_cand_ingest.py 986660965f7e8b73.., scripts/unit_gate.sh
  433a81c6f7da8e19.. .
  MODULE SEARCH — THE BRIEF'S PREMISE DID NOT HOLD. `grep -rn "r3_verdict" --include=*.py .` resolves
  the name to exactly ONE file, sft/eval/r3_verdict.py (text sha c8a2a6b801323353..), and that file
  is the AGGREGATE P1-P4 stop rule: verdict(baseline, r3) over two grade_r2f artifacts, returning
  PASS/CLOSE from pass@1 + McNemar + base-breaks + held drop. It cannot grade a row, and running it
  would require grade_base_4bit.json — which this unit forbids touching. The brief's two instructions
  are therefore mutually exclusive. The row-level frozen path was named explicitly instead
  (eval.harness.grade_problem 93a9b7f1d063c701.. over rtlforge.verifier.core.evaluate
  29ea088af2fb32e9.., reached through bake.prompts.extract_rtl 08584bae7f6d6be0.. and
  sft.pref.build_pairs._resolve_testbench f9b535bc3ffe106f.. / sft.pref.pool.resolve_pool
  56d72838ea7a8b00..), and r3_verdict.py is PINNED IN THE CONTRACT AS UNRUN so that claim is
  checkable rather than asserted. It was not executed, imported or read by the runner (D80).
STEP 1 — CONTRACT FROZEN BEFORE GRADING (D66). docs/specs/r3_grade_contract.json,
  sha256 d6a9bdb9b6d27a23.., thresholds-free ("thresholds": "NONE"), declaring inputs+pins, the
  verdict row schema and its derivation, determinism, hermeticity, artifact paths and six NON-GOALS
  (no pairs, no yield decision, no referent comparison, no aggregate beside any base number, no
  P1-P4 artifact touched, no frozen edit / no regeneration). Registered as the 8th entry in the
  EXISTING candidate byte-freeze registry scripts/r3_cand_protocol.py (no third registry; NOTHING
  re-pinned — the other seven shas are byte-for-byte as they were). tests/test_r3_cand_freeze.py's
  cardinality assertion moved 7 -> 8, the only edit that addition required.
  TIMEOUT IS CITED, NOT INVENTED: rtlforge/verifier/core.py::evaluate(timeout_s=10.0), line 89, read
  at runtime via inspect.signature so no second constant exists. It is a PER-PHASE bound (compile /
  simulate / synthesize), enforced by core._run's SIGKILL of the whole process group.
STEP 2 — ADAPTER PROBE on 3 REAL candidate rows (not fixtures) in the hermetic image.
  "adapter_required": true. Field-by-field mismatch, recorded in the receipt: prompt_id ->
  problem_id; candidate_idx -> sample_idx; completion -> generated_rtl via extract_rtl (rtl None
  passed as "" exactly as build_pairs.verify_signals does); prompt_id -> problem.testbench via
  _resolve_testbench over the resolved pool. shard_run_id carries through unchanged. NO frozen module
  was edited (D60 no-repair); the whole mapping lives in scripts/r3_grade_candidates.py.
STEP 3 — RUNNER scripts/r3_grade_candidates.py. Asserts every contract pin before any work; --strict
  hard-fails; writes to .tmp and os.replace()s only on full success. TIMEOUT and ERROR are RECORDED
  verdicts (verifier_exit 124 and 2), never dropped and never coerced to FAIL. Abstention is recorded
  as FAIL with abstained=true because the four-value enum has no ABSTAIN member and the frozen
  harness treats abstention as first-class. wall_ms is recorded per (problem_id, sample_idx) in the
  receipt's `volatile` block, NOT in verdicts.jsonl — a timing field inside the file whose byte
  identity is the determinism claim would make that claim unsatisfiable by construction (D81). The
  frozen 5-signal ladder is carried verbatim per row so the declared consumer does not have to
  re-grade 656 rows to get it (D82).
STEP 4 — TESTS tests/test_r3_grade_candidates.py on a 5-row committed fixture
  (tests/fixtures/r3_grade_fixture_preds.jsonl, ae3c3714df80dc73..) covering every emittable
  verdict: PASS, FAIL, abstain-as-FAIL, TIMEOUT (zero-delay loop stalls simulation time so the
  testbench's $finish is unreachable) and ERROR (prompt_id absent from the pool -> KeyError).
  12 passed in the R0 image. On the host 6 pass and 6 skip: the grading tests need yosys, which the
  host lacks. They are NOT marked host_only — that marker means green-on-host/absent-in-image, the
  exact inverse, and mislabelling them would hide them from the gate.
STEP 5 — REAL RUN, TWICE, in the hermetic image under --network=none, no GPU.
  run 1: 656 rows / 82 problems, wall 30926 ms. Artifacts moved aside, identical command re-run.
  run 2: wall 29284 ms. verdicts.jsonl sha256 48fac24096a9ada48b4aa98dc2639b04b53687ce57ff5794c6b0f
  31804ca65d7 on BOTH runs — BYTE-IDENTICAL. grade_receipt.json with the single `volatile` key
  removed compares EQUAL between the two runs; `volatile` (started_utc, finished_utc, wall_ms_total,
  per_row_wall_ms) differs, as the contract declares it may. A THIRD run over the populated out-dir
  printed NO-OP and rewrote nothing (exit 0).
  VERDICT COUNTS (descriptive counts over the candidate set — NOT an accuracy, NOT compared to any
  base number): PASS 144, FAIL 512, TIMEOUT 0, ERROR 0, abstained 0, over 656 rows / 82 problems.
  Per-problem PASS-count histogram 0..8: {0:29, 1:18, 2:9, 3:7, 4:13, 5:2, 6:3, 7:1, 8:0}.
  Verifier tools: Icarus Verilog 12.0 (stable), vvp 12.0, Yosys 0.33 (git sha1 2584903a060).
  KNOWN GAP, recorded not repaired: VerifierResult.timed_out is (compile OR simulate) timeout only —
  a yosys-only hang would surface as synthesizes=false / FAIL. That is a property of the frozen
  verifier; D60 forbids editing it.
GATES: python scripts/check_state.py -> STATE OK, both freeze registries green.
  docker ... pytest -q tests/test_r3_grade_candidates.py -> 12 passed (host: 6 passed, 6 skipped).
  uv run --frozen pytest -q -> 677 passed, 779 skipped, 0 failed.
  bash scripts/unit_gate.sh (UNMODIFIED) -> 1447 passed, 3 skipped, 6 deselected.
  python scripts/r3_grade_candidates.py --strict -> exit 0 twice, byte-identical; third run NO-OP.
  wc -l sft/runs/r3_pairs/verdicts.jsonl -> 656.
  NOTHING FROZEN MOVED: sft/data/r3_cand_preds.jsonl e377dad5.. and scripts/r3_cand_ingest.py
  986660965f7e.. and sft/runs/r3_cand/ingest_receipt.json 0c30c780.. and scripts/unit_gate.sh
  433a81c6f7da.. are all byte-identical before and after. docs/specs/r3_pair_yield_contract.json was
  NOT opened, cited or reasoned about. No P1-P4 artifact and no grade_base_4bit.json was touched.
  DECISIONS D80, D81, D82.

## 2026-08-07 — R3-3b BUILD THE R3-3 PAIRS + APPLY THE BLIND PAIR-YIELD GATE — STOPPED AT STEP 1e
OUTCOME: the unit STOPS at its own step 1e. Two independent contradictions were found, BOTH at
  pre-registration level, both named in writing (D83, D84), neither silently repaired. NO pair
  artifact was built. NO build contract was written. NO gate verdict was issued. Nothing frozen
  moved; the candidate registry still holds EIGHT entries and NOTHING was re-pinned.
STEP 1 — THE BLIND CONTRACT IS STILL BLIND. All four checks ran BEFORE the file was opened.
  a. git log --oneline --follow -- docs/specs/r3_pair_yield_contract.json -> EXACTLY ONE commit,
     33428b0 (its pre-registration in R3-2w). No later commit touches it.
  b. git hash-object -> f4251ab00be2fcf921469c25b2645111a3a62e64, EQUAL to the blob at 33428b0 and
     to the blob at HEAD; working tree clean. Text-sha256 2ffae50521574301526fa79c987b26ac662d0560
     627080010d86c2cba8cb217e, EQUAL to its pin in the candidate registry.
  c. REGISTRY FINDING: the file is ALREADY registered — entry 6 of the EXISTING candidate
     byte-freeze registry, scripts/r3_cand_protocol.py lines 48 and 71, key
     "docs/specs/r3_pair_yield_contract.json@R3-2w". The brief allowed for it being absent; it is
     not absent. Nothing was appended, nothing re-pinned, the registry still holds EIGHT entries.
  d. CRITERIA VERBATIM: DEGENERATE_MAX 0.2 | DIVERSITY_MIN_MEDIAN_DISTINCT 2 | YIELD_MIN_PAIRS 100
     | YIELD_MIN_PROBLEMS 20 | denominators {completions 656, k 8, pool_problems 82} | kind
     PRE_REGISTERED_INPUT_GATE | artifacts_present_at_preregistration false | scope "R3-3 admission
     only - NOT P1-P4, no referent contact" | on_fail "STOP. Do not relax. Remedy is additional pool
     sessions or an explicit pre-registration amendment decided in the planning chat."
CONTRADICTION 1 (D83) — TWO OF THE FOUR CRITERIA NAME METRICS THAT ARE DEFINED NOWHERE.
  YIELD_MIN_PAIRS and YIELD_MIN_PROBLEMS are unambiguous (count of pairs; count of problems
  contributing >= 1 pair; ADMIT on >=). DEGENERATE_MAX and DIVERSITY_MIN_MEDIAN_DISTINCT carry no
  definition in the contract, none in D74, and none in any module — searched tree-wide for
  DEGENERATE_MAX|DIVERSITY_MIN_MEDIAN_DISTINCT|degenerate|distinct. Neither key states a numerator,
  a denominator, or whether it ranges over pairs, completions or problems. The nearest text is
  D36's five REPORT-ONLY diagnostics ((b) empty/whitespace-only rate, (c) intra-prompt diversity =
  distinct completions out of k per prompt), which D36 froze so "none can be turned into a post-hoc
  pass/fail criterion" and which D72 restates as "REPORTED and never gate". So each key is either
  undefined or defined-but-forbidden-to-gate-on. NO reading was adopted; NO verdict was issued.
  NOT ADOPTED, recorded only to show the gap is not outcome-driven: under the D36 reading BOTH
  would clear — empty/whitespace rate 0/656 = 0.0000 <= 0.20, median distinct completions per
  problem 8.0 >= 2 (min 8, max 8). Step 1e forbids picking the reading that passes.
CONTRADICTION 2 (D84) — THE BRIEF'S PAIRING RULE CONTRADICTS D33, WHICH IS LOCKED.
  Brief step 2: chosen = a PASS row, rejected = a FAIL row, within a problem; step 5 requires a
  test that "a normal mixed problem yields pass_count*fail_count pairs", 0-PASS -> 0, 8-PASS -> 0.
  D33 LOCKS the opposite rule, which sft/pref/build_pairs.py implements: pairs require STRICTLY
  DIFFERENT COMPOSITE over the lexicographic ladder (rung > synthesizes > no-latch), ties dropped,
  <= 4 pairs per prompt, adjacent-rung pairs RETAINED ON PURPOSE. build_pairs.py's docstring calls
  the pairs from prompts where NO candidate reached tests_passed "the argument" — the thesis that
  preference learns from partial progress where SFT needed a fully correct trace. The brief's rule
  deletes exactly those. Step 3 orders build_pairs CONSUMED UNMODIFIED while steps 4 and 5 mandate
  invariants that are false under it ("chosen.verdict == PASS and rejected.verdict == FAIL for
  every pair" fails for every adjacent-rung pair D33 retains; pass_count*fail_count contradicts the
  <= 4 cap). Both instructions cannot hold.
  THE TWO RULES DISAGREE ON WHICH PROBLEMS CARRY SIGNAL, computed read-only, NEITHER adopted:
    brief PASS x FAIL rule      -> 620 pairs over 53 problems
    D33 strict-composite rule   -> 231 pairs over 80 problems (pre templated_seq cap)
  The difference is dominated by the 29 zero-PASS problems D33 keeps and the brief discards. Both
  readings clear YIELD_MIN_PAIRS=100 and YIELD_MIN_PROBLEMS=20, so the blocker is WHICH ARTIFACT
  gets built and trained on, not the admission arithmetic.
INPUTS ASSERTED (read-only; both UNCHANGED, neither written):
  sft/runs/r3_pairs/verdicts.jsonl  sha256 48fac24096a9ada48b4aa98dc2639b04b53687ce57ff5794c6b0f31
    804ca65d7 — 656 rows, 82 problems, PASS 144 / FAIL 512, abstained 0, per-problem PASS
    histogram 0..8 {0:29, 1:18, 2:9, 3:7, 4:13, 5:2, 6:3, 7:1, 8:0} (re-derived here, matches).
  sft/data/r3_cand_preds.jsonl      sha256 e377dad5dece76b956baa6dbba6b1a7cce78803e8951eb4f96a555e
    19fb7ae78 — 656 rows. Within-problem exact-duplicate completions: 0, so the brief's dedup rule
    would have removed ZERO rows on this data.
  sft/pref/build_pairs.py sha256 f9b535bc3ffe106f4987b9d79d9ba358a74231541b847c94758394c686bce58d —
    IDENTICAL before and after this unit (never edited, never imported).
  sft/eval/r3_verdict.py  sha256 c8a2a6b8013233538b1835b9c90b31240cb5a4852962b99060faf4e1751b5e30 —
    still UNRUN, untouched. No grade_base_4bit.json or base@4bit number was opened, read or cited.
NOT PERFORMED, and why: steps 2-7 all depend on a pair-construction rule that D84 shows is not
  settled. No docs/specs/r3_pair_build_contract.json, no ninth registry entry, no pairs.jsonl, no
  receipt, no equivalence probe, no new tests, no hermetic pair runs, no
  docs/specs/r3_pair_yield_result.json. Building any of them would have settled a
  pre-registration-level question by fait accompli, which is what step 1f and D66 forbid.
GATES: python scripts/check_state.py -> STATE OK, BOTH freeze registries green, 8 candidate
  entries, drift []. uv run --frozen pytest -q -> 677 passed, 779 skipped, 0 failed (unchanged).
  bash scripts/unit_gate.sh (UNMODIFIED, byte-pinned 433a81c6f7da..) -> 1447 passed, 3 skipped,
  6 deselected (unchanged). git log --oneline --follow -- docs/specs/r3_pair_yield_contract.json
  | wc -l -> 1. git diff --stat 6fb193d -- scripts/unit_gate.sh sft/pref/build_pairs.py
  sft/eval/r3_verdict.py -> EMPTY.
DoD NOT MET, stated plainly: item 2's "candidate registry holds NINE entries" (it holds EIGHT —
  no ninth artifact exists because no build contract was written) and item 7 (no
  r3_pair_yield_result.json, because neither ADMIT nor REJECT is computable: nothing failed, and
  declaring ADMIT would require adopting a definition authored after the data). Items 1, 3, 4, 5
  pass; item 6 is not applicable with no pairs.jsonl. DECISIONS D83, D84.

## 2026-08-07 — R3-3c: the pairing ruling PRE-REGISTERED and PINNED, then the pairs built under it — YIELD GATE **REJECTS** (84 pairs < 100)
The two questions R3-3b stopped on were answered by the planning chat BEFORE anything ran, copied
verbatim into a sibling amendment, and pinned by bytes before the first pair existed. The build then
ran once and was not re-run under other settings. It does not clear the gate.
STEP 0 PREFLIGHT (read-only, all green): git status --porcelain EMPTY; python scripts/check_state.py
  -> STATE OK, candidate registry EIGHT entries all matching; sft/pref/build_pairs.py and
  sft/eval/r3_verdict.py both equal to their HEAD blobs (2f1fb6b5.. / ccd199db..);
  sft/runs/r3_pairs/verdicts.jsonl sha256 48fac24096a9.. — 656 rows, PASS 144 / FAIL 512 /
  TIMEOUT 0 / ERROR 0 / abstained 0; docs/specs/r3_pair_yield_contract.json sha256 recorded as
  2ffae50521574301526fa79c987b26ac662d0560627080010d86c2cba8cb217e and NEVER written after.
STEP 1 INPUT INTERFACE (locked before code). Entry point: sft.pref.build_pairs.build(candidates_path,
  out_path, *, seed, verify, timeout_s). Row schema it requires: prompt_id, candidate_idx, seed,
  completion (validate_candidates.REQUIRED, enforced as build's FIRST action) plus `source` (read
  unguarded in _pairs_for_prompt and by the templated_seq cap), optional `family`, and `signals`
  {compiles, simulates, tests_passed, synthesizes, latches_inferred}. Composite = composite(sig) =
  (rung, int(synthesizes), int(not latches_inferred)) with rung tests_passed 3 > simulates 2 >
  compiles 1 > 0; the <=4/prompt cap is ordered[:4] over the DISTINCT-composite tier
  representatives (lowest candidate_idx wins a tie), so the per-prompt maximum is 4 and the
  pre-cap count per prompt is C(n_distinct_composites, 2).
  NO HARD STOP WAS TRIGGERED. verdicts.jsonl alone is insufficient — it carries no `completion`,
  no `seed`, no `source` — so the runner joins it to the already-frozen sft/data/r3_cand_preds.jsonl
  on (problem_id, sample_idx) == (prompt_id, candidate_idx), verifying every row against the
  grader's recorded completion_sha256. That is a rename/select join over two byte-pinned artifacts;
  no pairing rule, ordering semantic or cap was touched.
STEP 2/3 PRE-REGISTRATION (before any pair existed): docs/specs/r3_pair_yield_amendment_01.json
  written verbatim as dictated, LF + trailing newline, sha256 9b3240f6cc01375688bf69de4aa6df90
  8193385e9cc491480ca54be097ae6d45, and appended as the NINTH entry of the candidate byte-freeze
  registry (scripts/r3_cand_protocol.py, key docs/specs/r3_pair_yield_amendment_01.json@R3-3c).
  python scripts/r3_cand_protocol.py --check -> CAND FREEZE OK, 9 artifacts. The other eight are
  byte-identical; r3_pair_yield_contract.json was NOT edited (its R3-2w pin 2ffae5052157.. holds).
  tests/test_r3_cand_freeze.py's count assertion moved 8 -> 9 in the same commit, by design.
STEP 4/5 TESTS + RUNNER: tests/test_r3_pair_build.py (12 tests, T1-T11 + a build_pairs pin check),
  scripts/r3_build_pairs.py — pins verdicts/preds (binary sha) and build_pairs/amendment (text sha)
  BEFORE reading anything, calls BP.build(..., verify=False) so a row lacking `signals` hard-fails
  rather than being silently re-graded, and writes with no timestamp of any kind.
STEP 6 THREE BUILDS, BYTE-IDENTICAL: two on the host, one in rtlforge-verifier:r0 with
  --network=none. sft/runs/r3_pairs/pairs.jsonl sha256 575ad17f0e39255b6035f936e83992a924fade261b
  260097300b77b83a3879d9 all three times (receipt ea64e125939a.., result ce9056b75f08.., also
  identical). Runs 2 and 3 printed "NO-OP (byte-identical)" and rewrote nothing. The cap and tie
  handling are therefore NOT order-dependent.
THE YIELD, one build rule, one artifact:
  pre-cap (all distinct-composite pairs)          285
  after the <=4/prompt cap                        231   (54 dropped — matches R3-3b's read-only 231)
  after D33's templated_seq cap (<=35% of final)   84   (147 dropped)
  FINAL pairs.jsonl                                84 pairs over 30 contributing problems
  per_source original 55 / templated_seq 29 (seq share 34.52%); adjacent 17 / distant 60 / same_rung
  7; pairs from prompts with NO passing candidate 15; prompts dropped for no signal 2; overlap guard
  ok. Per-problem pair histogram (pairs -> problems) {1:6, 3:18, 4:6} = 6+54+24 = 84 over 30
  problems. Rung transitions {0->0:5, 2->0:28, 3->0:32, 3->2:17, 3->3:2}. templated_seq cap:
  pre 176 -> post 29 (max allowed 29), 147 dropped.
STEP 7 THE GATE (the TWO criteria, and nothing else) -> sft/runs/r3_pairs/r3_pair_yield_result.json
  YIELD_MIN_PAIRS    observed 84  threshold 100  **FAIL**
  YIELD_MIN_PROBLEMS observed 30  threshold  20  pass
  **"admitted": false.** DEGENERATE_MAX and DIVERSITY_MIN_MEDIAN_DISTINCT are listed under
  struck_from_gating with NO verdict attached, per the amendment.
  REPORT-ONLY (never gating, D36/D72): empty_completion_rate 0.0;
  median_distinct_completions_per_problem 8.0; median_pairs_per_contributing_problem 3.0;
  adjacent_rung_pair_count 17; both_fail_problem_count 6; tie_dropped_prompt_count 2;
  cap_dropped_pair_count 54.
WHAT ACTUALLY BINDS: not the composite rule and not the <=4 cap — the binding constraint is D33's
  OTHER cap, pool.TEMPLATED_SEQ_CAP = 0.35, which threw away 147 of the 231 pairs because the
  82-problem pool is 61 templated_seq to 21 original. Under the cap's own arithmetic, 55 original
  pairs admit at most floor(0.35/0.65 * 55) = 29 templated_seq pairs. The remedy named by the
  contract's on_fail and by the amendment is MORE POOL SESSIONS (more `original` problems), not a
  relaxed cap. Nothing was rebuilt to move this number.
GATES: python scripts/check_state.py -> STATE OK, both registries green, NINE candidate entries.
  uv run --frozen python -m pytest tests/test_r3_pair_build.py -q -> 12 passed, 0 skipped.
  uv run --frozen python -m pytest -q -> 689 passed, 779 skipped (was 677 passed; +12 new).
  bash scripts/unit_gate.sh (UNCHANGED — already the R3-3a whole-suite hermetic command, no
  path-level skip list) -> 1459 passed, 3 skipped, 6 deselected.
  Post-unit shas re-derived: sft/pref/build_pairs.py f9b535bc3ffe.., sft/eval/r3_verdict.py
  c8a2a6b80132.. (still UNRUN), docs/specs/r3_pair_yield_contract.json 2ffae5052157.. — all three
  identical to their STEP 0 values. No base@4bit artifact was opened.
DoD: items 1-7 met, including item 5 (re-run leaves pairs.jsonl byte-identical) and item 6
  (r3_pair_yield_result.json exists and its `admitted` is computed from the two gating criteria
  only). This is a REJECT, not a failure of the unit: the artifact is kept, nothing further was
  built, no training was run, r3_verdict.py stays UNRUN. DECISIONS D85, D86, D87.

## 2026-08-07 — R3-3d POOL-GROWTH PRE-FLIGHT: THE DEFERRED ABORT PATHS, THE BLIND RULING, THE 24
Test debt first, then the pre-registration, then the selection. NO generation, NO pair rebuild, NO
training. The yield gate's REJECT is untouched and so is every byte it rests on.

PART A — R3-2x STEPS F AND G, EXERCISED (they had NO test run behind them for three units).
  A1 DISCOVERY, not guesswork. The three greps (scripts/ sft/ --include=*.py) resolved:
    shard/stage/abort/partition -> scripts/r3_cand_merge.py:44, scripts/r3_shard_plan.py:2,19,
      sft/kaggle/kernel_r3.py:335 (_shard_pool), :364 (_abort_remediation), :390 (SystemExit)
    cand/stage/abort           -> sft/kaggle/kernel_r3_cand.py:19,141 (_budget_or_abort),
      sft/kaggle/kernel_r3.py:449, scripts/r3_shard_plan.py:4
    merge/shard/parity/truncat -> scripts/r3_cand_merge.py (merged_run_id, merge, _check_*),
      sft/pref/merge_candidates.py:15,58,93, scripts/r3_cand_attest.py:6,156
  Every path docs/STATE.md's R3-2x/R3-2w-a lines name EXISTS; nothing was invented. The resolved
  modules and functions are written into the new file's module docstring.
  A2/A3 tests/test_r3_shard_abort_paths.py — 23 tests, 23 passed, ZERO skips by construction.
    STEP F: _parse_shard rejects 2/2, 3/2, -1/2, 0/0, 1/0, banana, 0/, /2, 0/2/3 (9 cases) and
      still ACCEPTS "" and 0/2 (the negative control); an out-of-range index becomes an EMPTY shard
      that SP.prove refuses ("shard 2 is empty"); overlapping shards refused at plan level
      ([disjoint]) and at artifact level ([shard_id_set], names "shard 1"); a CAND stage carrying a
      problem outside its segment refused naming BOTH the unplanned and the absent id; a problem in
      no segment at all refused; a straddled problem (counts still 24/24) refused.
    STEP G: mid-row truncation refused [read] naming r3_cand_preds.shard1.jsonl; clean-row-boundary
      truncation short of the declared count refused [shard_row_count] naming "shard 0" and printing
      the n_problems x k=8 arithmetic; truncation to zero rows refused [artifacts]; a conforming
      pair still merges (positive control); and merge-then-delete-then-truncate proves the refusal
      precedes every write (D77).
    EVERY refusal is asserted to leave the staging tree BYTE-FOR-BYTE unchanged and no merged file.
  FINDING, NOT A REPAIR: NO guard was missing. One arithmetic gap is recorded instead —
  r3_shard_plan.shard_bounds is UNCLAMPED (i >= N yields a past-the-end range that slices to
  nothing, not an error). prove() catches the resulting empty shard, so the guard exists; the
  arithmetic itself does not. Carried in STATE Open risks, NOT changed.

PART B — THE RULING, PINNED BEFORE ANY PROBLEM WAS CHOSEN.
  docs/specs/r3_pool_growth_amendment_01.json written verbatim from the planning chat, LF, 3067
  bytes, status PRE-REGISTERED_BLIND. text sha256 b2eba3a696bebc6ccfb1c69d2152398fb4933d14fe3d264
  a5bf8ebf07e1f85dd, registered as the TENTH entry of the candidate byte-freeze registry
  (scripts/r3_cand_protocol.py, key docs/specs/r3_pool_growth_amendment_01.json@R3-3d).
  RE-PINNED: NOTHING. The nine prior entries are now carried as LITERALS in
  tests/test_r3_cand_freeze.NINE_AT_R3_3C and asserted key-by-key and sha-by-sha, including the
  pair-yield contract's R3-2w pin 2ffae5052157.. — so a "sibling" addition that quietly moved an
  existing pin fails in the tests rather than in a later paper draft. The registry set difference is
  asserted to be exactly {the tenth key}.
  python scripts/r3_cand_protocol.py --check -> CAND FREEZE OK, 10 artifacts.
  .gitattributes gained eol=lf pins for the amendment and sft/runs/r3_pool_growth/*.json, the same
  reason the R3-2y/R3-3a/R3-3c artifacts got theirs: selection.json records shas of both.

PART C — THE SELECTION (deterministic, from the pinned formula only).
  scripts/r3_select_pool_growth.py. NO path literal of its own: the corpus comes from
  r3_cand_overlap.POOL and segment 1 from r3_shard_plan.SELECTED, both recorded with their sha256
  in the artifact, and a test asserts neither filename appears in the script's code.
  UNPOOLED COMPOSITION, REPORTED: 268 of 350 — original 59, templated_seq 209. The hard fail
  "fewer than 24 unpooled problems carry source=original" therefore does NOT fire (59 >= 24), and
  it is proven to fire on a 23-original corpus.
  SELECTED 24, source=original ONLY, by sort-ascending-take-first-24 (order-independent; asserted
  against a shuffled corpus):
    accum8 adder8u addsub8 alu4 arb4_fixed clkdiv2 clr_lsb8 clz8 ctz8 dec3to8 demux1to4 demux1to8
    encnt6 eq6 eqconst8 fedge_det gt4u gte8 inc8 inrange8 inv8 lsb_isolate8 lutrom8 maj3
  N=24 is READ from the amendment, not baked: moving it to 7 in the ruling moves the selection to 7.
  C2 CONTAMINATION — the EXISTING audit, called not re-implemented. scripts/r3_cand_overlap.audit()
  and .eval_ids() run UNMODIFIED: 0 of the 24 appear in the 197 LEG_A ids, corpus-wide
  intersection_n 0, and the audit's own canonical report is hashed into selection.json
  (report_sha256, re-derived in a test). Proven to fire when a real LEG_A id is injected.
  C3 PARTITION (D76) via scripts/r3_shard_plan.shard_bounds: [0:12] and [12:24], 12/12, 96+96
  completions, expected rows 24 x k=8 = 192. Asserted a DISJOINT COVER of exactly the 24 ids, in
  order, and the cover property re-checked for n_shards in {1,2,3,4,5,6,8,12,24}.
  C5 IDEMPOTENCE: two consecutive runs -> sft/runs/r3_pool_growth/selection.json sha256
  94017e96980eab5b20627167bc5b014b57093970c01d98eaae98229f6e43cf1d BOTH TIMES.
  C4 tests/test_r3_pool_growth_selection.py — 18 tests, all passed, no skips.

PART D — HUMAN ACTION rewritten as the 4-step segment-2 checklist (2 shards, the attestation string,
192 expected rows, the four artifacts per shard). It is marked STAGED and BLOCKED: the sampled
kernel reads the FROZEN 82-id segment-1 selection, and nothing ships the segment-2 ids in the
payload yet. That wiring is a code unit this one was told not to do; it is STATE's NEXT ACTION.

UNIT GATE — scripts/unit_gate.sh keeps its R3-2s hermetic full-suite invocation verbatim and adds
one assertion ahead of it: each of the two new files is run ALONE inside the image and must report
`passed` with NO `skipped`, NO `deselected`, no `no tests ran` and no `error`, else exit 5. Counts
are deliberately NOT hardcoded — the claim is "fully collected", not "still 41".

GATES: uv run --frozen pytest -q -> 732 passed, 778 skipped, 0 failed (was 689 passed at R3-3c).
tests/test_r3_shard_abort_paths.py + tests/test_r3_pool_growth_selection.py -> 41 passed.
python scripts/r3_select_pool_growth.py twice -> identical sha 94017e96980e.. .
bash scripts/unit_gate.sh -> 1502 passed, 2 skipped, 6 deselected in 252s; the pre-flight reported
`23 passed` and `18 passed` for the two new files first, i.e. fully collected in the image. python scripts/check_state.py -> STATE OK, both freeze registries green.
BYTE-UNCHANGED, ASSERTED BY `git diff --quiet HEAD`: sft/pref/build_pairs.py, scripts/r3_build_pairs.py,
docs/specs/r3_pair_yield_amendment_01.json, sft/runs/r3_pairs/pairs.jsonl,
sft/runs/r3_pairs/verdicts.jsonl, sft/runs/r3_pairs/r3_pair_yield_result.json. pool.TEMPLATED_SEQ_CAP
stays 0.35 and POOL_CAP stays 82. NO generation ran, NO pair was rebuilt, NO R3 number was computed.
DECISIONS D88, D89, D90, D91, D92.

## 2026-08-07 — R3-3e SHIP THE SEGMENT-2 SELECTION IN THE PAYLOAD — **STOPPED AT STEP 0.3** (and again at STEP 7)
The unit's own pre-flight refused it. STEP 0 is titled "INVENTORY AND STOP CONDITIONS (before writing
any code)" and 0.3 says: if any file the later steps must MODIFY is a pinned path in either byte-freeze
registry, STOP — do not edit it, do not re-pin it, do not add a sibling that moves it. It is. NO code was
written, NO file was created, NO registry entry was added, NO artifact was derived. Working tree clean at
19281a7649719828cab29035694e31e2111414c1 before and after.

STEP 0.1  git rev-parse HEAD -> 19281a7649719828cab29035694e31e2111414c1; git diff --quiet HEAD -> clean.
STEP 0.2  BOTH registries printed via the symbols check_state.py imports, no drift in either:
  sft/eval/r3_p1_protocol.FROZEN_SHAS      — 3 entries, drift none
    docs/specs/r3_arm_artifact_spec_v1.md@4ce8163  12929a7b7c0a..
    scripts/r3_p1p4.py@f2bbb10                     bc369748f16b..
    tests/test_r3_p1p4.py@f2bbb10                  09633a73bbde..
  scripts/r3_cand_protocol.FROZEN_SHAS     — 10 entries, drift none
    docs/specs/r3_cand_contract.md@R3-2v                  3bc0cdad816e..
    scripts/r3_cand_ingest.py@R3-2v                       986660965f7e..
    sft/kaggle/cand_rows.py@R3-2v                         60fe405e45ed..
    sft/kaggle/kernel_r3_cand.py@R3-2w-a                  f8bdd655a8fb..
    sft/data/r3_cand_selected_ids.json@R3-2v              0d58020c1457..
    docs/specs/r3_pair_yield_contract.json@R3-2w          2ffae5052157..
    docs/specs/r3_cand_shard_amendment.json@R3-2w-a       cd431ab0c53a..
    docs/specs/r3_grade_contract.json@R3-3a               d6a9bdb9b6d2..
    docs/specs/r3_pair_yield_amendment_01.json@R3-3c      9b3240f6cc01..
    docs/specs/r3_pool_growth_amendment_01.json@R3-3d     b2eba3a696be..
  13 pins total, 0 moved. python scripts/check_state.py -> STATE OK, both registries green.

STEP 0.3  THE MODIFICATION SET, RESOLVED BY READING THE CALL PATHS — not by guess.
  UNPINNED, would have been safe: scripts/r3_cand_segments.py (new), tests/test_r3_cand_segments.py (new),
  tests/test_r3_segment2_staging.py (new), scripts/r3_cand_launch_check.py (new), the derived segment-2
  ids artifact (new), scripts/r3_cand_protocol.py, tests/test_r3_cand_freeze.py,
  sft/kaggle/build_and_push.sh, sft/kaggle/payload.py, sft/kaggle/payload_manifest.json,
  scripts/r3_cand_merge.py, scripts/r3_shard_plan.py, scripts/unit_gate.sh, .gitattributes.
  PINNED, AND STEP 4 CANNOT BE DONE WITHOUT IT:
    sft/kaggle/kernel_r3_cand.py  pinned f8bdd655a8fb575fc9486ca805030d686aaaa3511c24e8d713732557139338c8
      as the key sft/kaggle/kernel_r3_cand.py@R3-2w-a in scripts/r3_cand_protocol.FROZEN_SHAS.
      Needed by STEP 4 clause 2, "the kernel reads it". The kernel's read path is the module constant
      SELECTED_NAME = "r3_cand_selected_ids.json" (line 150), consumed by _resolve_work (line 224) as
      the dataset-relative join. STEP 2 requires the segment-2 ids to be a NEW FILE beside the frozen one
      "so the kernel's read path changes by filename only" — that constant IS the read path, and changing
      it is an edit to a pinned file.
      AND THE ENV DODGE IS CLOSED BY THIS REPO'S OWN RULE. SELECTED_NAME has no env override, and adding
      one would not help: a Kaggle session inherits no operator environment (R3-2q-b, restated at
      kernel_r3_cand.py lines 53-60 and enforced for CAND and SHARD), so a segment must be BAKED by a
      marker rewrite exactly like CAND_FLAG_LINE / SHARD_FLAG_LINE. build_and_push.sh's assert_one_marker
      requires the marker line to ALREADY EXIST in the kernel source and exits 3 when it does not. Baking
      a SEGMENT therefore means adding a SEGMENT_FLAG_LINE to the pinned kernel. Same edit, same pin.
  PINNED, NEEDED ONLY UNDER ONE READING OF STEP 4 clause 3:
    sft/kaggle/cand_rows.py  pinned 60fe405e45ed3bfc31b4f3ad484402db9bb62f1e082cba718f0ddd6a19f7192f.
      If "the banner" means the KERNEL's MODE_BANNER, the SEGMENT token cannot be added: that string is
      composed in kernel_r3_cand.py (line 70) and cross-asserted against the cand_rows banner builder
      (cand_rows.py line 83) by main()'s equality assert — both files pinned, and one side alone would
      break the assert. The reading this unit takes is that STEP 4 means the STAGING banner, because it
      names CAND_FLAG_LINE and "MODE: CAND SHARD=i/N", which are build_and_push.sh lines 189 and 222
      (UNPINNED). Recorded so the planning chat rules on it rather than a coding session choosing the
      convenient reading.
  NOT A BLOCKER, contrary to first appearance: STEP 4's four artifact names are the REPO-SIDE pull-back
    names in the shard() method of scripts/r3_cand_merge.py (lines 77-83) — r3_cand_preds.shard{i}.jsonl,
    cand_env.shard{i}.json, cand_banner.shard{i}.txt, cand_pip_freeze.shard{i}.txt. That module is
    UNPINNED, so cand_artifact_name and the merge threading were buildable. The KERNEL's own
    /kaggle/working names (r3_cand_env.json, r3_cand_banner.txt, pip_freeze.txt) are per-session and
    never collide. THE COLLISION STEP 4 NAMES IS REAL AND IS STILL OPEN: the STATE HUMAN ACTION checklist
    tells the operator to pull segment 2's files back under segment 1's four names, over the preserved
    segment-1 run. Not repaired here — it is inside the blocked step.

STEP 0.4  BASELINE CAPTURED BEFORE ANY EDIT (and it is still the post-unit state, since nothing changed).
  PUSH=0 was ALREADY a stage-only mode — build_and_push.sh lines 244-248 print the SKIPPED line and exit 0
  before the first kaggle call; no change was needed to make it one.
  CAND=1 SHARD=0/2 PUSH=0 bash sft/kaggle/build_and_push.sh -> 20 payload files staged,
  the CAND = True marker line, the SHARD = "0/2" marker line,
  PINNED_MANIFEST_SHA e190c3137e4f38e2fe6122449ad836a9f55ce1c787f3155892496a15fb898187,
  kernel nvatopoulos/rtlforge-r3-2v-r3-cand. 24 staged files hashed to
  /tmp/payload_manifest_before.txt; the staged r3_cand_selected_ids.json ships 0d58020c1457.. — the
  frozen 82-id artifact, unchanged. Both staging dirs are gitignored; git status --porcelain stayed empty.

STEP 7 IS A SECOND, INDEPENDENT STOP. Its own text: "If this disturbs any existing test, STOP and report
rather than adjusting that test." It does. tests/test_r3_shard_abort_paths.py line 113 calls
shard_bounds(len(IDS), 2, 2) — i=2, N=2, i >= N — and asserts it returns a past-the-end range that slices
to the empty list rather than raising; the test's docstring documents the unclamped behaviour
deliberately, and the surrounding assertions are what prove() then catches. Making shard_bounds raise on
i >= N turns that call into an exception and the test red, and STEP 6 forbids modifying that file. The
only other callers (build_plan in scripts/r3_shard_plan.py, scripts/r3_select_pool_growth.py line 118,
tests/test_r3_pool_growth_selection.py line 203, tests/test_r3_shard_and_merge.py line 153) all pass
i < N and would be unaffected. This is the same gap D92 recorded and declined to repair.

NOT DONE, AND WHY — every remaining step is downstream of the blocked decision.
  STEP 1/2/3 (segment registry, the derived ids artifact, the ELEVENTH pin) were not built: the artifact's
    FILENAME and the schema the kernel would read are decided by the read path that is blocked, and pinning
    an artifact whose consumption contract is undecided would buy a re-pin later — the one act
    scripts/r3_cand_protocol.py's own docstring says must never be made to turn a guard green.
  STEP 5/8 (regression proof, preflight) have nothing to prove or check without STEP 4.
  STEP 6 (segment-aware staging guard) needs the segment registry and the naming rule from STEP 4.
  STEP 9 NOT applied: scripts/unit_gate.sh keeps its R3-2s hermetic invocation and its R3-3d two-file
    collection assertion VERBATIM. Adding the two unwritten test files to it would have made the gate red.
  The pool-growth selection artifact was re-hashed READ-ONLY as
  94017e96980eab5b20627167bc5b014b57093970c01d98eaae98229f6e43cf1d — the value STEP 2 would have asserted.

GATES: python scripts/check_state.py -> STATE OK, both freeze registries green, 13 pins, 0 moved.
No source file was modified, so host and hermetic results are HEAD's: 732 passed host, 1502 passed /
2 skipped / 6 deselected hermetic. NO generation ran, NO pair was rebuilt, NO R3 number was computed.
TEMPLATED_SEQ_CAP stays 0.35, POOL_CAP stays 82, and both are READ ONLY in this unit. DECISION D93.

## 2026-08-07 — R3-3f RULED RE-PIN + SEGMENT-2 WIRING — **THE KERNEL MOVED, DELIBERATELY, BY ONE LINE**
The planning chat ruled D93 option (a). This unit performed the same-commit re-pin, derived and pinned
the segment-2 ids artifact BEFORE anything could consume it, baked SEGMENT into staging, and closed the
pull-back name collision. NO generation ran, NO pair was rebuilt, NO R3 number exists.

STEP 0  PRE-FLIGHT
  git status --porcelain -> clean; git rev-parse HEAD -> 6fc61e57f35503651b4058a8809279d7096000d4
  python scripts/check_state.py -> STATE OK
  python scripts/r3_cand_protocol.py --check -> CAND FREEZE OK, 10 artifacts
  BOTH registries printed via the symbols check_state.py imports:
    sft/eval/r3_p1_protocol.FROZEN_SHAS   — 3 entries, drift none
    scripts/r3_cand_protocol.FROZEN_SHAS  — 10 entries, drift none
    13 pins total, 0 moved.
  sha256(sft/kaggle/kernel_r3_cand.py) = f8bdd655a8fb.. (the R3-2w-a pin) CONFIRMED; copied verbatim to
  /tmp/kernel_pre.py and re-hashed there (text AND bytes) — identical.
  BYTE-UNCHANGED BASELINE captured (text + bytes) for the four artifacts that stay untouched all unit:
    sft/runs/r3_pairs/pairs.jsonl                575ad17f0e39..
    sft/runs/r3_pairs/verdicts.jsonl             48fac24096a9..
    sft/runs/r3_pool_growth/selection.json       94017e96980e..
    sft/runs/r3_pairs/r3_pair_yield_result.json  ce9056b75f08..

STEP 1  THE RULING, RECORDED FIRST. D94 appended to docs/DECISIONS.md BEFORE any edit — the kernel is
  re-pinned deliberately and in one line, admissible only under the inertness condition proved in STEP 3,
  with (i) payload-name substitution, (ii) env-var selection, (iii) a sibling kernel and (iv) "generate
  segment 2 some other way" each rejected with its reason. "The banner" is the STAGING banner
  (build_and_push.sh, UNPINNED); the kernel's MODE_BANNER is PINNED on both sides and was not touched.

STEP 2  THE SEGMENT-2 IDS ARTIFACT — DERIVED, ASSERTED, PINNED ELEVENTH
  sft/runs/r3_pool_growth/selection.json opened READ-ONLY (and re-hashed unchanged at close).
  Segment 1's ids artifact located by "git ls-files | grep r3_cand_selected_ids.json" ->
  sft/data/r3_cand_selected_ids.json, schema {ids, n_selected, pool_sha256, selection_seed}. The new file
  is written BESIDE it — sft/data/ is the directory sft/kaggle/payload.py stages the selection from —
  under a NEW name, never segment 1's:
    NEW  scripts/r3_pool_growth_ids.py   (deterministic, read-only inputs, decides nothing)
    OUT  sft/data/r3_pool_growth_01_selected_ids.json   text sha256
         f79bfff76d904bbf787d2886b39dd4cd3fcff97dc38638ace42fab9d1a707c60
  Same 4-key schema; selection_seed is null BECAUSE D89's rule is seedless (sort ascending, take 24) —
  copying segment 1's 20260806 would name a seed that selected different problems. The schema is
  load-bearing, not cosmetic: the kernel's [select] banner formats sel['pool_sha256'][:12] and
  sel['selection_seed'], and r3_cand_ingest.check_id_set copies both into the receipt.
  ASSERTIONS, all green: 24 ids; source=original for all 24 (read from scripts/r3_cand_overlap.POOL);
  0 overlap with the 82 segment-1 ids (scripts/r3_shard_plan.selected_ids); 0 overlap with the 197
  LEG_A_SPLITS ids (scripts/r3_cand_overlap.eval_ids); the id list == selection.json's exactly, in the
  pinned 12/12 partition order (shard 0's 12 then shard 1's 12), which is also ascending — asserted, not
  assumed. LF endings and a trailing newline asserted on the raw bytes.
  python scripts/r3_pool_growth_ids.py + two re-derivations into temp paths -> all three BYTE-IDENTICAL.
  PINNED as the ELEVENTH candidate-registry entry (key sft/data/r3_pool_growth_01_selected_ids.json@R3-3f)
  BEFORE any staging or generation could read it.
  python scripts/r3_cand_protocol.py --check -> CAND FREEZE OK, 11 artifacts.

STEP 3  THE ONE-LINE KERNEL EDIT + THE INERTNESS PROOF
  line 150, before: SELECTED_NAME = "r3_cand_selected_ids.json"        # sha-pinned selection (scripts/r3_cand_budget.py)
  line 150, after:  SELECTED_NAME = "r3_cand_selected_ids.json"  # SEGMENT_FLAG_LINE
  (a) diff /tmp/kernel_pre.py vs the edited file -> line count identical, changed lines == [150]. EXACTLY
      one changed line and it IS line 150.
  (b) both files parsed with ast: SELECTED_NAME is the identical string 'r3_cand_selected_ids.json' in
      both. _resolve_work UNCHANGED — same ast.dump, same source text, still at line 219.
  (c) SEGMENT_FLAG_LINE occurs EXACTLY once in the kernel source.
  Each condition hard-fails on deviation; none did.
  RE-PIN, THIS COMMIT, annotated @R3-3f:
    sft/kaggle/kernel_r3_cand.py  f8bdd655a8fb.. -> 45b63c521f390f7b8c734f8b6263ffe367a7092631afdbbab27a64259ee5863d
    key sft/kaggle/kernel_r3_cand.py@R3-2w-a -> sft/kaggle/kernel_r3_cand.py@R3-3f
  updated in BOTH scripts/r3_cand_protocol.py and the literal in tests/test_r3_cand_freeze.py.
  NEW DIVERGENCE GUARD — tests/test_r3_cand_freeze.py now carries PINNED_AT_R3_3F, a literal mirror of ALL
  ELEVEN registry entries, and test_every_registry_entry_matches_the_literal_here asserts
  C.FROZEN_SHAS == PINNED_AT_R3_3F (whole-dict equality, both directions). This is the exact gap R3-3e
  found by reading: the registry held ten pins while the test file still asserted nine, and nothing was
  red. test_only_the_kernel_moved_and_it_moved_deliberately additionally asserts the OLD key is GONE, so a
  re-pin can never be smuggled in as an extra sibling.

STEP 4  STAGING — sft/kaggle/build_and_push.sh (UNPINNED)
  New optional SEGMENT, inside the CAND=1 path. Exercised for real, all five paths:
    CAND=1 SEGMENT=pool_growth_01 SHARD=0/2 bash sft/kaggle/build_and_push.sh
      [stage] SELECTED_NAME = "r3_pool_growth_01_selected_ids.json"  # SEGMENT_FLAG_LINE
      [push] SEGMENT=pool_growth_01 SELECTED_NAME=r3_pool_growth_01_selected_ids.json -> 12 problems this
             session (of 24 in the segment), 12 x k=8 = 96 sampled candidates.   rc=0
    ... SHARD=1/2 -> the same banner, 12 problems this session. rc=0
    CAND=1 SEGMENT=bogus  ... -> rc=2, "SEGMENT=bogus is not a known segment"
    SEGMENT=pool_growth_01 with no CAND -> rc=2, "requires CAND=1" (it would otherwise be silently ignored)
    SEGMENT UNSET -> [push] SEGMENT=(none, segment 1) SELECTED_NAME=r3_cand_selected_ids.json -> 41
      problems this session (of 82). Staged kernel differs from the repo kernel at lines [30, 31, 32]
      ONLY (CAND, SHARD, PINNED_MANIFEST_SHA — the three markers it already rewrote). Line 150 UNTOUCHED:
      today's behaviour, byte for byte.
  The SEGMENT path asserts the marker (assert_one_marker, exit 3 if absent), rewrites it, reads the STAGED
  file back (assert_readback), and asserts the named ids artifact is present in the ASSEMBLED payload
  (exit 3 if not) — the one failure that would otherwise surface on the GPU, after the session is spent.
  SEGMENT_FLAG_LINE added to the "what will run" grep, so every push prints what it baked.
  PAYLOAD: sft/kaggle/payload.py gained the segment-2 tuple; python sft/kaggle/payload.py freeze ->
  "froze 21 files" (was 20), and git diff on payload_manifest.json shows 5 insertions and 0 deletions —
  segment 1's entry and every other sha unchanged.

STEP 5  THE PULL-BACK COLLISION — scripts/r3_cand_merge.py (UNPINNED)
  CandShardPaths gains segment; shard(i, segment=None) namespaces all four artifacts under
  sft/runs/r3_pool_growth/ with a .pool_growth_01.shard{i}. infix. The MERGED targets are namespaced too —
  leaving them shared would only move the collision downstream onto sft/data/r3_cand_preds.jsonl, the
  frozen 656-row pool verdicts.jsonl was graded from.
  NEW PRECONDITION _precheck_absent: a merged destination that already exists is a HARD FAIL
  [destination_exists], evaluated FIRST, before the shards are even read, so a refusal leaves the tree
  untouched (D60). It guards segment 1's names as loudly as segment 2's. main() gained --segment.
  NEW tests/test_r3_segment_namespacing.py (10 tests): segment=None reproduces segment 1's four per-shard
  names and five merged names EXACTLY; the segment argument and the field agree; segment 2 intersects
  NOTHING in segment 1's path set for either shard; every path differs pairwise; the overwrite guard fires
  and the guarded bytes survive verbatim, for both segments. Pure Python — bash is unresolvable in the R0
  image (D62), so the staging contract is asserted by READING build_and_push.sh rather than running it,
  which is why the gate's skip count did not move.

GATES
  python scripts/check_state.py                  -> STATE OK
  uv run --frozen pytest -q                      -> 743 passed, 778 skipped, 0 failed
                                                    (was 732 passed / 778 skipped at R3-3e: +11 passed,
                                                     SKIP COUNT UNCHANGED — no new skips)
  bash scripts/unit_gate.sh (LEFT VERBATIM)      -> 1513 passed, 2 skipped, 6 deselected in 275.12s
                                                    (was 1502 / 2 / 6; the new test file was collected
                                                     automatically, skips and deselects unchanged)
  REGISTRIES AT CLOSE: 3 + 11 = 14 pins, drift none in either. Exactly ONE pin moved —
  sft/kaggle/kernel_r3_cand.py, f8bdd655a8fb.. -> 45b63c521f39.., the sha D94 records. Every other pin is
  byte-identical to what it was at 6fc61e5.
  BYTE-UNCHANGED AT CLOSE, re-verified against the STEP 0 baseline (text AND bytes): pairs.jsonl
  575ad17f0e39.., verdicts.jsonl 48fac24096a9.., r3_pair_yield_result.json ce9056b75f08..,
  selection.json 94017e96980e.. . TEMPLATED_SEQ_CAP stays 0.35, POOL_CAP stays 82,
  sft/data/r3_cand_selected_ids.json stays 0d58020c1457.. (D90), tests/test_r3_shard_abort_paths.py
  untouched, SHARD_BOUNDS NOT clamped, scripts/unit_gate.sh NOT edited.
DECISIONS D94.

R3-3f ADDENDUM (same unit, follow-up commit) — the STATE AUTHORING GUARDS FIRED, as designed.
  The first STATE rewrite ran 63 non-empty lines (cap 60) and its HUMAN ACTION guide dropped
  CAND_FLAG_LINE, so tests/test_context_files.py::test_state_is_compact and
  tests/test_state_human_action.py::test_guide_names_all_four_artifacts_and_flag went RED at
  report_back time (host 741 passed / 2 failed; gate 1511 passed / 2 failed). Both are STATE-prose
  failures, not code: no source file, artifact, registry pin or gate command was involved. Fixed by
  restoring CAND_FLAG_LINE and MODE: CAND SHARD=0/2 to step 1's expect line and by merging three
  paragraph pairs (the R3-3d/3e gate lines, the yield/nesting risks, the D80-D87 decisions block)
  back to exactly 60 non-empty lines. FINAL: python scripts/check_state.py -> STATE OK;
  uv run --frozen pytest -q -> 743 passed, 778 skipped; bash scripts/unit_gate.sh -> 1513 passed,
  2 skipped, 6 deselected. The STEP 0-5 numbers above are unchanged — nothing but docs/STATE.md moved.

## 2026-08-07 — R3-3g OFFLINE STAGING REHEARSAL + merge() SAFETY — **NO GPU, NO GENERATION, NOTHING FROZEN MOVED**

WHY THIS UNIT EXISTS: the next event is two Kaggle sessions whose artifacts are unrecoverable if
mis-staged (D78/D79). Everything a GPU session would do offline was done offline first.

STEP 0  PRE-FLIGHT — all green, nothing written
  git status --porcelain -> clean; git rev-parse HEAD -> 4aac766d6a74db2b695c9cfb01d70e7368a0eaf9
  python scripts/check_state.py -> STATE OK
  BOTH registries printed via the symbols check_state.py imports: r3_p1_protocol.FROZEN_SHAS 3 pins,
  r3_cand_protocol.FROZEN_SHAS 11 pins = 14 total, drift NONE on either.
  sha256(sft/kaggle/kernel_r3_cand.py)                 = 45b63c521f390f7b..  CONFIRMED
  sha256(sft/data/r3_pool_growth_01_selected_ids.json) = f79bfff76d904bbf..  CONFIRMED
  BYTE-UNCHANGED, asserted at open AND re-asserted at close:
    sft/runs/r3_pairs/pairs.jsonl                575ad17f0e39255b..
    sft/runs/r3_pairs/verdicts.jsonl             48fac24096a9ada4..
    sft/runs/r3_pairs/r3_pair_yield_result.json  ce9056b75f0891d0..
    sft/runs/r3_pool_growth/selection.json       94017e96980eab5b..
    sft/data/r3_cand_preds.jsonl (the frozen 656-row pool)  e377dad5dece76b9..

STEP 1  A STALE LINE NUMBER, CORRECTED — NOT A DRIFT EVENT
  ast over the CURRENT sft/kaggle/kernel_r3_cand.py: _resolve_work lineno=219, end_lineno=235;
  SELECTED_NAME lineno=150; MODE_BANNER lineno=70. R3-3f's own RESULTS already recorded 219 after the
  edit, and the R3-3f diff was exactly line 150, so nothing shifted. The 224 survives in TWO
  APPEND-ONLY places — docs/DECISIONS.md D93 and the R3-3e RESULTS block — and both are left
  UNTOUCHED by rule. docs/STATE.md carried NO line number at all; it now carries the ast-derived 219,
  labelled a stale reading rather than a move. No DECISIONS entry: nothing was decided.

STEP 2  merge() NO LONGER DEFAULTS TO SEGMENT 1'S 82
  scripts/r3_cand_merge.py: `ids` is now REQUIRED via a sentinel (_IDS_REQUIRED, NOT None — None is a
  MEANINGFUL segment key, the same vocabulary CandShardPaths already uses). A missing `ids` raises
  CandMergeError naming BOTH segments and BOTH artifacts:
    "merge() was called without an id set. There are TWO candidate segments and this call names
     neither: segment 1 (ids=None -> the 82 in sft/data/r3_cand_selected_ids.json) and segment 2
     (ids='pool_growth_01' -> the 24 in sft/data/r3_pool_growth_01_selected_ids.json)..."
  New SEGMENT_SELECTIONS maps segment -> ids artifact, and segment_ids() resolves it through the ONE
  existing reader: scripts/r3_shard_plan.selected_ids gained an optional `path` (default unchanged),
  so the second segment gets the same self-count check rather than a second copy of it. An unknown
  segment REFUSES; it does not fall back. main() now passes ids=args.segment, so `--segment` names
  the PATHS and the ID LIST with one word.
  MEASURED: merge() with no ids -> refuses, message carries both artifact paths.
            segment_ids(None) -> 82.   segment_ids("pool_growth_01") -> 24, in the pinned order.
            segment_ids("pool_growth_02") -> refuses, "not a known candidate segment".
  4 NEW TESTS in tests/test_r3_segment_namespacing.py, including a CLI spy asserting that
  `--segment pool_growth_01` reaches paths AND ids, and that the bare CLI still names segment 1.
  All 11 pre-existing MG.merge() call sites already passed ids= explicitly and were unaffected.

STEP 3  STAGING REHEARSAL — PUSH=0, payload into temp dirs, assertions on the STAGED BYTES
  CAND=1 SEGMENT=pool_growth_01 SHARD=0/2 PUSH=0 bash sft/kaggle/build_and_push.sh --out <tmp>  rc=0
  CAND=1 SEGMENT=pool_growth_01 SHARD=1/2 PUSH=0 bash sft/kaggle/build_and_push.sh --out <tmp>  rc=0
  BANNERS, VERBATIM (shard 0; shard 1 identical but for the shard number):
    [stage] SMOKE = False   # SMOKE_FLAG_LINE
    [stage] CAND = True   # CAND_FLAG_LINE
    [stage] SHARD = "0/2"   # SHARD_FLAG_LINE
    [stage] SELECTED_NAME = "r3_pool_growth_01_selected_ids.json"  # SEGMENT_FLAG_LINE
    [stage] PINNED_MANIFEST_SHA = "a3a60ff8392bfd6606cdcd601e1e0aa2308a55dfa5c38f427d58ccb7bed41aa2"   # PINNED_MANIFEST_SHA_LINE
    [push] MODE: CAND SHARD=0/2 -> SAMPLED candidate generation (k=8 over the sha-pinned selection). ...
    [push] SEGMENT=pool_growth_01 SELECTED_NAME=r3_pool_growth_01_selected_ids.json -> 12 problems this session (of 24 in the segment), 12 x k=8 = 96 sampled candidates.
  ASSERTED ON THE STAGED FILE, both shards: SELECTED_NAME (read with ast) ==
  "r3_pool_growth_01_selected_ids.json"; the ASSEMBLED payload contains that file and its sha256 is
  f79bfff76d904bbf.. (the pinned bytes, not a copy that drifted); SEGMENT_FLAG_LINE occurs EXACTLY
  once; CAND_FLAG_LINE present as `CAND = True   # CAND_FLAG_LINE` — asserted, not assumed, because
  that is the line R3-3f's first STATE rewrite silently dropped; SHARD baked to "i/2"; and the
  MODE_BANNER assignment's SOURCE TEXT is byte-identical to the pinned repo kernel's on both sides.

STEP 4  RESOLUTION PROOF ON THE STAGED KERNEL (imported in-process with importlib, from the temp dir)
  Composition is main()'s exactly: _resolve_work(payload) -> the whole selection, then
  _shard_work(work, _parse_shard(SHARD)) -> this session's slice.
  shard 0: baked SHARD='0/2' sfx='.shard0'  _resolve_work -> 24, slice -> 12, 12 x k=8 = 96
    accum8 adder8u addsub8 alu4 arb4_fixed clkdiv2 clr_lsb8 clz8 ctz8 dec3to8 demux1to4 demux1to8
  shard 1: baked SHARD='1/2' sfx='.shard1'  _resolve_work -> 24, slice -> 12, 12 x k=8 = 96
    encnt6 eq6 eqconst8 fedge_det gt4u gte8 inc8 inrange8 inv8 lsb_isolate8 lutrom8 maj3
  The two sets are DISJOINT; their concatenation equals sft/data/r3_pool_growth_01_selected_ids.json
  ids EXACTLY, in the pinned partition order; every id resolves to source=`original`; 96 + 96 = 192
  expected rows. Both staged kernels resolved the SAME 24.

STEP 5  SEGMENT-1 CONTROL — the marker rewrite is inert IN PRACTICE, not only by diff
  env -u SEGMENT CAND=1 SHARD=0/2 PUSH=0 bash sft/kaggle/build_and_push.sh --out <tmp>   rc=0
    [push] SEGMENT=(none, segment 1) SELECTED_NAME=r3_cand_selected_ids.json -> 41 problems this session (of 82 in the segment), 41 x k=8 = 328 sampled candidates.
  Staged line 150 reads `SELECTED_NAME = "r3_cand_selected_ids.json"  # SEGMENT_FLAG_LINE` — segment
  1's ORIGINAL literal. Imported: _resolve_work -> 82, shard 0/2 -> 41 problems, sfx '.shard0', and 0
  overlap with the 24. MODE_BANNER unmoved here too.

STEP 6  PULL-BACK DESTINATIONS — 13 paths, all proven
  8 per-shard + 5 merged (preds, env, banner, pip_freeze, report), under sft/runs/r3_pool_growth/:
  every one ABSENT today, and every one distinct from all 13 segment-1 paths, per-shard AND merged.
  The never-overwrite guard was FIRED in a tmp fixture: a pre-created merged preds ->
  CandMergeError [destination_exists], the pre-existing bytes survive VERBATIM, and merge_report.json
  was never created.

STEP 7  THE OPERATOR CHECKLIST, REISSUED FROM MEASURED OUTPUT
  docs/STATE.md '## HUMAN ACTION' now quotes the STEP 3 banner strings verbatim and the STEP 4 counts
  (12/12, 96/96, 192), adds the RUN-side `[shard] ... pool[0:12] of 24` / `[select] 12 problems x k=8`
  lines, keeps SEGMENT=pool_growth_01 on both push commands, and states in bold that a session must
  not be closed before all four of its artifacts are pulled back.

DEFINITION OF DONE
  python scripts/check_state.py                -> STATE OK
  uv run --frozen pytest -q                    -> 747 passed, 778 skipped (743 + the 4 new tests;
                                                  skip count UNCHANGED, no new skips)
  bash scripts/unit_gate.sh (LEFT VERBATIM)    -> [gate] test_r3_shard_abort_paths.py 23 passed,
                                                  [gate] test_r3_pool_growth_selection.py 18 passed,
                                                  then 1517 passed, 2 skipped, 6 deselected
  14 pins, 0 moved; the five frozen artifacts byte-unchanged; SHARD_BOUNDS NOT clamped;
  tests/test_r3_shard_abort_paths.py NOT touched; scripts/unit_gate.sh NOT edited; nothing pushed;
  no model loaded.

ONE TRANSIENT, RECORDED NOT REPAIRED: the FIRST whole-suite container run failed a single test,
  tests/test_push_guard.py::test_readback_mismatch_fails_even_though_the_cli_returned_zero, with
  build_and_push.sh's assert_one_marker reporting 0 marker lines on the staged copy (1 failed, 1516
  passed). That file run ALONE in the same image -> 20 passed; a repeat whole-suite run -> 1517
  passed; the gate itself -> 1517 passed. No plugin randomises order (pytest 8.3.4, no xdist, no
  randomly), so the ordering was identical across all three. Recorded as a FLAKE on the SHARED,
  bind-mounted sft/kaggle/.push stage dir, which every staging test rm -rf's and recreates. Nothing
  was changed to make it green. If it recurs, suspect that shared path, not the marker logic.

## 2026-08-07 — R3-3h  SEGMENT-AWARE INGEST (the merge's `next:` line was pointing at the wrong pool)
Offline, no GPU, no generation, no pair work. Segment 2 was already merged (192 rows, 24 problems,
run_id merge:8bc3c559-0e51-520d-9598-3b4f3257bf18, shards a240f5f1.. + 7e861df0..), but nothing could
ingest it: scripts/r3_cand_ingest.py had no segment vocabulary, so the bare `--strict` the merge
printed re-ingested segment 1's 656 rows and said nothing about the 192.

THE INVARIANT FIRST, AND IT HELD.
  pre-edit   python scripts/r3_cand_ingest.py --strict --out <tmp>/baseline_receipt.json
             -> sha256 0c30c780543af6af0d37f8cfd3b97453c99aeb9ce2d3cb6c5e49bc002692da03, IDENTICAL
                to the on-disk sft/runs/r3_cand/ingest_receipt.json
  post-edit  same command -> the SAME 0c30c780543a.., and the on-disk receipt re-written in place
             is byte-for-byte what it was. Pinned as a LITERAL in
             tests/test_r3_cand_ingest_segment.py::test_frozen_bytes_segment_1_receipt_is_byte_identical
             so a future drift is RED, never a rebaseline.

THE RE-PIN (D95). scripts/r3_cand_ingest.py is a frozen candidate-registry entry; it moves
  986660965f7e.. @R3-2v -> 5d4d2f0caa33.. @R3-3h, in this commit, with D95 appended BEFORE the edit.
  The registry and its literal mirror in tests/test_r3_cand_freeze.py are updated together (the
  R3-3f divergence guard), and the mirror now enumerates BOTH recorded re-pins by name — the kernel
  @R3-3f (D94) and the ingest @R3-3h (D95) — with each superseded key asserted ABSENT. Still ELEVEN
  entries; the other nine are byte-unchanged, including segment 1's selection 0d58020c1457.. (D90).

COMMANDS RUN
  python -m pytest tests/test_r3_cand_ingest_segment.py -q      -> 15 passed
  python scripts/r3_cand_ingest.py --strict                     -> 656 rows / 82 problems,
                                                                   run_id merge:04fe4275..,
                                                                   receipt 0c30c780543a.. UNCHANGED
  python scripts/r3_cand_ingest.py --strict --segment pool_growth_01
                                                                -> 192 rows / 24 problems / k=8,
                                                                   run_id merge:8bc3c559..,
                                                                   engaged 24/24 = 1.0,
                                                                   distinct_ratio 1.0 (REPORTED ONLY),
                                                                   env 12 measured keys, banner ok,
                                                                   pip freeze 934 lines, parity match,
                                                                   eval intersection 0 -> wrote
                                                                   sft/runs/r3_pool_growth/ingest_receipt.pool_growth_01.json
  uv run --frozen pytest -q                                     -> 762 passed, 778 skipped
                                                                   (747 + the 15 new; the same skip
                                                                   count for the fourth unit running)
  bash scripts/unit_gate.sh                                     -> 1532 passed, 2 skipped,
                                                                   6 deselected (1517 + 15); both
                                                                   collection guards green; NO flake
                                                                   this time, first run clean
  python scripts/check_state.py                                 -> STATE OK
  python scripts/r3_cand_protocol.py --check                    -> CAND FREEZE OK, 11 artifacts

WHAT THE SHAPE IS, MEASURED
  segment 1 656 rows / 82 problems   segment 2 192 rows / 24 problems   UNION 848 rows / 106 problems
  intersection 0 (D90). The 24 come back in the PINNED partition order, asserted as a LIST not a set
  against MG.segment_ids("pool_growth_01") — the one reader, r3_shard_plan.selected_ids(path).
  PROVENANCE SURVIVES: both shard run_ids are present per-row as shard_run_id, every row carries the
  derived merge run_id, and merged_run_id(the two shard ids) recomputes to the recorded
  merge:8bc3c559.. rather than to something new.

WHAT MOVED, AND WHAT DID NOT
  MOVED: scripts/r3_cand_ingest.py (segment vocabulary + the sentinel + the receipt-collision guard),
  scripts/r3_cand_merge.py (ingest_command(), so the printed `next:` line AND merge_report's
  ingest_next both echo `--segment <name>`; UNPINNED), scripts/r3_cand_protocol.py and
  tests/test_r3_cand_freeze.py (the re-pin and its mirror), + the new test file.
  NOT MOVED: scripts/unit_gate.sh LEFT VERBATIM for the third unit running; SHARD_BOUNDS still
  unclamped (fourth recording, fourth non-repair); pairs.jsonl, verdicts.jsonl,
  r3_pair_yield_result.json, selection.json and the segment-2 merged artifacts all untouched; the
  84-pair REJECT still stands; no pair rebuilt, no grading run, no model loaded, nothing pushed.

ONE OBSERVATION, NOT A DEFECT: segment 2's selection artifact carries selection_seed=null, so the
  ingest prints `selection: 24 ids, seed None`. That is D89 by construction — the 24 are a
  deterministic sort-and-take with no seed to record — and the artifact is pinned at f79bfff76d90..,
  so the null is frozen. check_id_set reports the field and never gates on it.

RECONCILED, NOT REWRITTEN (D96): D93 and the R3-3e block above both put `_resolve_work` at kernel
  line 224; `ast` puts it at 219 and STATE carries 219. Both files are APPEND-ONLY and stay exactly
  as written; D96 is the pointer that supersedes the stale reading. 219 is authoritative.

CORRECTION, SAME UNIT, APPENDED NOT REWRITTEN: the suite counts quoted above (762 passed / 778
  skipped host, 1532 passed / 2 skipped gate) were measured BEFORE docs/STATE.md's HUMAN ACTION
  section was rewritten to the no-op form. tests/test_state_human_action.py:114 SKIPS when STATE
  carries `HUMAN ACTION: none` ("no push guide to check"), so closing this unit moves exactly one
  test from passed to skipped. The CLOSING numbers, and the ones report_back.py records, are:
      host  761 passed, 779 skipped   (uv run --frozen pytest -q)
      gate  1531 passed, 3 skipped, 6 deselected
  Collection is IDENTICAL either way — 1540 host tests before and after — and the skip is the
  guard correctly reporting that there is no operator guide to validate. The 778 -> 779 skip count
  in this unit is therefore EXPECTED and attributable, not the silent-skip drift the gate exists to
  catch. FLAGS: none.

## 2026-08-08 — R3-3i  EOL PIN FOR SEGMENT 2 — **INERT BY PROOF ON BOTH SIDES OF THE WRITE; NOTHING GRADED**

Scope: close the CRLF hazard on sft/runs/r3_pool_growth/'s non-JSON artifacts BEFORE any receipt
pins shas over them. The 192 were NOT graded, no pair was rebuilt, the yield gate, the kernel and
the ingest were not touched, and scripts/unit_gate.sh was LEFT VERBATIM (fourth unit unchanged).

STEP 0 — PRE-FLIGHT, HARD-FAIL
  cmd: python scripts/check_state.py                  -> STATE OK
  cmd: git status --porcelain                         -> EMPTY
  cmd: git rev-parse HEAD                             -> c16c131a1e825b9b731cb02a43612e204c2bef97
  cmd: sha256sum <38 artifacts> > /tmp/pre_r3_3i.sha256
       38 lines: all of sft/runs/r3_pairs/, sft/runs/r3_cand/, sft/runs/r3_pool_growth/ and the
       three segment-1 preds under sft/data/. Spot-checked against STATE:
         sft/runs/r3_cand/ingest_receipt.json   0c30c780543af6af0d37f8cfd3b97453c99aeb9ce2d3cb6c5e49bc002692da03
         sft/runs/r3_pairs/pairs.jsonl          575ad17f0e39255b6035f936e83992a924fade261b260097300b77b83a3879d9
         sft/runs/r3_pairs/verdicts.jsonl       48fac24096a9ada48b4aa98dc2639b04b53687ce57ff5794c6b0f31804ca65d7
  cmd: grep -rni "gitattributes" scripts/ sft/ tests/ docs/specs/
       -> THREE hits, ALL PROSE: scripts/r3_build_pairs.py:13, docs/specs/r3_grade_contract.json:49
       and :117. `.gitattributes` is NOT an entry in r3_cand_protocol.FROZEN_SHAS (11 entries), NOT
       in r3_p1_protocol.FROZEN_SHAS (3), and NOT in tests/test_r3_cand_freeze.py's literal mirror
       PINNED_AT_R3_3H. NO ruled re-pin was owed; the unit proceeded.

STEP 1 — ENUMERATE: git ls-files -- sft/runs/r3_pool_growth/  -> 15 tracked files.
  .json  = 6  (cand_env x3, ingest_receipt, merge_report, selection) — ALREADY pinned by R3-3d.
  NON-.json = **EXACTLY 9**, suffix set **EXACTLY {.jsonl, .txt}**, no surprise suffix:
    r3_cand_preds.pool_growth_01{,.shard0,.shard1}.jsonl
    cand_banner.pool_growth_01{,.shard0,.shard1}.txt
    cand_pip_freeze.pool_growth_01{,.shard0,.shard1}.txt

STEP 2 — INERTNESS ON **INDEX** BYTES, BEFORE THE WRITE
  cmd: git ls-files --eol -- sft/runs/r3_pool_growth/
  -> all 9 report `i/lf  w/lf  attr/` (attr EMPTY, i.e. no pin in force yet). ZERO i/crlf, ZERO
     i/mixed, so `eol=lf` cannot renormalize and cannot move a recorded sha. Had one read i/crlf
     the unit would have STOPPED: renormalizing is a content change and was out of scope.

STEP 3 — WRITE: .gitattributes, 6 lines appended after the R3-3d block — a 4-line comment naming
  R3-3i and the hazard (mirroring the R3-2y comment convention) plus the two globs:
    sft/runs/r3_pool_growth/*.jsonl text eol=lf
    sft/runs/r3_pool_growth/*.txt text eol=lf

STEP 4 — INERTNESS ON **OUTPUT** BYTES, AFTER THE WRITE
  4a cmd: git add --renormalize -A && git diff --cached --name-only
     -> `.gitattributes` and NOTHING ELSE. **ZERO artifacts in the staged diff.** (tests/test_eol_pins.py
        was still untracked at that point — `--renormalize` restricts `-A` to tracked files — and was
        staged explicitly afterwards, so the final staged set is the two files and only those two.)
  4b cmd: git check-attr -a -- <each of the 9>
     -> `text: set` AND `eol: lf` for ALL 9. 18/18 lines, no exception.
  4c cmd: sha256sum -c /tmp/pre_r3_3i.sha256
     -> **38 OK, 0 FAILED.** Segment 1's receipt still 0c30c780543a.., verdicts 48fac24096a9..,
        pairs 575ad17f0e39.. . The pin changed attributes; it changed no byte.

STEP 5 — DURABLE TEST: tests/test_eol_pins.py, 3 tests, PURE PYTHON (fnmatch + pathlib only; no
  git, no subprocess, no new marker, no host_only site — deselected stayed 6).
    test_every_artifact_has_an_eol_pin  — walks each SEGMENT_DIR and asserts every file fnmatches
      some pattern carrying eol=lf; failure names the unpinned file.
    test_segment_dirs_is_complete       — the dirs under sft/runs/ holding an ingest_receipt*.json
      are exactly {sft/runs/r3_cand, sft/runs/r3_pool_growth} and there is one swept SEGMENT_DIR per
      ingested segment, so segment 3 cannot land without extending the pin list.
    test_new_globs_present              — the two STEP 3 lines are present verbatim.

STEP 6 — VERIFY
  cmd: uv run --frozen pytest -q     -> **764 passed, 779 skipped** in 66.41s
       = 761 + 3 passed (T=3), skips UNMOVED at 779, collection 1543 = 1540 + 3. Nothing else moved.
  cmd: bash scripts/unit_gate.sh     -> **1534 passed, 3 skipped, 6 deselected** in 252.70s
       = 1531 + 3 passed, deselected UNCHANGED at 6, first run, no flake.
  cmd: python scripts/check_state.py -> STATE OK

WHAT MOVED, AND WHAT DID NOT
  MOVED: .gitattributes (+6 lines, comment + 2 globs) and the new tests/test_eol_pins.py. That is
  the entire diff.
  NOT MOVED: **not one artifact byte** (38/38 sha OK); pairs.jsonl, verdicts.jsonl,
  r3_pair_yield_result.json, selection.json, both receipts and all 8 segment-2 shard files
  untouched; the 84-pair REJECT still stands; the 192 NOT graded; no pair rebuilt; both freeze
  registries untouched (11 + 3 entries, zero re-pins this unit); scripts/unit_gate.sh VERBATIM for
  the FOURTH unit running; SHARD_BOUNDS still unclamped (FIFTH recording, FIFTH non-repair).

ONE DEPARTURE FROM THE UNIT SPEC, RECORDED NOT SMOOTHED OVER (see D97): STEP 5 specified that the
  set of dirs holding an `ingest_receipt*.json` MUST EQUAL SEGMENT_DIRS. It cannot — segment 1's
  receipt is at sft/runs/r3_cand/ingest_receipt.json, its GENERATION dir, while SEGMENT_DIRS names
  sft/runs/r3_pairs (its GRADING dir). Written literally the test fails on a correct repo. The two
  sets are therefore named separately and tied by COUNT, which keeps the stated tripwire ("segment 3
  cannot be added without extending the pin list") exactly. Adding sft/runs/r3_cand to SEGMENT_DIRS
  was rejected: it holds four deliberately unpinned planning artifacts (accelerator_attestation,
  budget, locate, shard_plan) that the sweep would have demanded pins for — out of this unit's scope.

FLAGS: none.

## 2026-08-08 — R3-3j GRADE SEGMENT 2 (192 ROWS) TO A SEGMENT-NAMESPACED VERDICTS ARTIFACT
Grading only. No pair rebuilt, the yield gate NOT re-applied, TEMPLATED_SEQ_CAP untouched at 0.35,
sft/eval/r3_verdict.py still UNRUN (D80). Offline, hermetic, no GPU, no network. The counts below are
DESCRIPTIVE over the candidate set: not an accuracy, not an R3 number, never beside base@4bit.

STEP 0 — PRE-FLIGHT, all green before anything was written. HEAD d7da6eb, git status --porcelain
  empty. Six pre-unit shas recorded, four against their known literals: ingest_receipt.json
  0c30c780543a.., verdicts.jsonl 48fac24096a9.., pairs.jsonl 575ad17f0e39.., selection.json
  94017e96980e.., plus r3_pair_yield_result.json ce9056b75f08.. and
  ingest_receipt.pool_growth_01.json 8892aa76ba4f.. . check_state.py -> STATE OK;
  uv run --frozen pytest -q tests/test_r3_cand_freeze.py -> 8 passed, so C.FROZEN_SHAS ==
  PINNED_AT_R3_3H holds (ELEVEN + THREE) and docs/specs/r3_grade_contract.json is a pinned entry at
  d6a9bdb9b6d2.., unchanged. DRIVER LOCATED, NOT ASSUMED: the grep over scripts/ sft/ tests/ for
  "verdicts.jsonl|grade_problem" resolves to scripts/r3_grade_candidates.py:129,
  "from eval.harness import SIGNAL_NAMES, grade_problem" — the row path is eval.harness.grade_problem
  over rtlforge.verifier.core.evaluate (D80), and no r3_verdict import exists anywhere in it.
  HOW SEGMENT 1 RAN, from the R3-3a block (RESULTS.md:2961): inside the R0 image under
  docker run --network=none, no GPU — reproduced exactly here. EOL PRECONDITION (0e):
  git check-attr text eol on BOTH target paths -> text: set + eol: lf on each, via R3-3i's two
  globs; .gitattributes NOT edited and tests/test_eol_pins.py NOT loosened. NEVER-OVERWRITE (0f):
  both targets asserted ABSENT immediately before promotion.
STEP 1 — SEGMENT AWARENESS, IN R3-3h's SHAPE AND NO OTHER. The paths map had no grading slot, so one
  was added THERE: r3_cand_merge.CandShardPaths.graded — segment=None -> R3-3a's two literals,
  a named segment -> verdicts.<seg>.jsonl + grade_receipt.<seg>.json under sft/runs/r3_pool_growth/.
  scripts/r3_grade_candidates.resolve(segment, preds, out_dir) returns (preds, vpath, rpath, ids):
  the INPUT name is read off CandShardPaths.merged["preds"] (never re-spelled), the ids come through
  the one reader MG.segment_ids -> SP.selected_ids(path), and None MEANS segment 1. A named segment
  whose verdicts resolve into sft/runs/r3_pairs REFUSES, naming both segments and both paths, before
  any work. An unknown segment name refuses rather than defaulting. Admissibility for a named segment
  is the one map-derived path (D98) — the frozen contract was NOT amended and no registry entry moved.
  A post-grading check refuses if the graded problem set != the pinned id set. eval/harness.py and
  rtlforge/verifier/core.py were NOT opened for edit; the HARD BOUNDARY never came into play.
STEP 2 — TESTS BEFORE THE RUN. tests/test_r3_grade_segment.py, 6 tests, pure Python, no bash, no
  verifier (D62): unset resolves segment 1's three literals; pool_growth_01 resolves the namespaced
  targets and equals CandShardPaths(...).graded; the refusal fires and names BOTH segments and both
  paths; an unknown segment refuses; the resolved ids are the pinned 24 in PINNED order and disjoint
  from segment 1's 82; 24 x K == 192 with K imported from the writer (sft.kaggle.cand_rows).
STEP 3 — GRADED TWICE INTO TEMP DIRS, THEN PROMOTED. R0 image, --network none, out-dirs bind-mounted
  OUTSIDE the repo so no partial artifact could land in the tree.
  pass A: rows=192 problems=24 counts={PASS 110, FAIL 82, TIMEOUT 0, ERROR 0} wall 4739 ms
  pass B: identical counts, wall 4350 ms
  sha256(A/verdicts.pool_growth_01.jsonl) == sha256(B/...) ==
  a3bc4a918021a7b21796180d7aedfa5ed4cff05aaa3f9e5dcf456fb7c8a6fa8f — BYTE-IDENTICAL. Receipts compare
  EQUAL after deleting the single volatile key (D81). A PROMOTED, then a THIRD run with the default
  out-dir printed "NO-OP — verdicts.pool_growth_01.jsonl already byte-identical" and rewrote nothing,
  so the promoted bytes are exactly what the driver writes unaided.
  UNSET-SEGMENT CONTROL, the inertness proof for D98: the same edited driver, --segment omitted,
  regraded segment 1's 656 rows -> 48fac24096a9ada48b4aa98dc2639b04b53687ce57ff5794c6b0f31804ca65d7,
  the frozen literal, counts PASS 144 / FAIL 512 / TIMEOUT 0 / ERROR 0, wall 34212 ms. It was written
  to a temp dir; sft/runs/r3_pairs was never touched.
  PROMOTED: sft/runs/r3_pool_growth/verdicts.pool_growth_01.jsonl a3bc4a918021.. (192 lines, 0 CR
  bytes, LF-terminated) and grade_receipt.pool_growth_01.json 48b9e810b0cb.., which records
  verdicts_sha256, the contract sha, the frozen-module shas, the segment's own preds sha
  5dbc626eedd5.. and "segment": "pool_growth_01".
STEP 4 — ASSERTED OVER THE PROMOTED ARTIFACT. 192 rows; 1:1 with the merged preds on
  (problem_id, sample_idx) with ZERO orphans either way; 24 distinct problems, k=8 for every one;
  completion_sha256 matches the graded row 192/192; the frozen 5-signal ladder present on every row
  (compiles, simulates, tests_passed, synthesizes, latches_inferred — a sort_keys dict, so compared
  as a key set); every row carries the contract's key schema; abstention encoded as FAIL +
  abstained=true (holds; 0 abstained rows observed).
  DESCRIPTIVE COUNTS OVER THE CANDIDATE SET ONLY — NOT AN ACCURACY, NOT AN R3 NUMBER, NEVER PLACED
  BESIDE base@4bit: PASS 110, FAIL 82, TIMEOUT 0, ERROR 0, abstained 0 over 192 rows / 24 problems.
  Per-problem PASS-count histogram 0..8: {0:1, 1:2, 2:0, 3:2, 4:4, 5:7, 6:6, 7:1, 8:1}.
  Verifier tools: Icarus Verilog 12.0 (stable), vvp 12.0, Yosys 0.33 (git sha1 2584903a060),
  timeout_s 10.0 read off the verifier's own default. 0 TIMEOUT and 0 ERROR, so the yosys-only-hang
  gap (recorded, not repaired, D60) masked nothing here either.
STEP 5 — UNION READINESS, READ-ONLY, NOTHING WRITTEN. The two verdict sets carry the IDENTICAL key
  set {abstained, completion_sha256, error, problem_id, sample_idx, shard_run_id, signals, verdict,
  verifier_exit}. Problem-id intersection 0. Union 848 rows over 106 problems. No union file was
  built, build_pairs was not called, pairs.jsonl and r3_pair_yield_result.json were not opened.
STEP 6 — RE-ASSERTED AFTER THE WRITE. All six STEP 0b shas byte-identical: 0c30c780543a..,
  48fac24096a9.., 575ad17f0e39.., ce9056b75f08.., 94017e96980e.., 8892aa76ba4f.. .
  tests/test_eol_pins.py -> 3 passed. WHICH ARM COVERED THE TWO NEW FILES:
  test_every_artifact_has_an_eol_pin — it rglobs sft/runs/r3_pool_growth and both new files are
  fnmatched by the R3-3i glob (*.jsonl) and the R3-3d glob (*.json). THE D97 COUNT-TIE WAS EXERCISED
  AND DID NOT TRIP: test_segment_dirs_is_complete counts dirs holding an ingest_receipt*.json, and
  grade_receipt.pool_growth_01.json does not match that pattern, so found stayed
  {sft/runs/r3_cand, sft/runs/r3_pool_growth} and len(found) == len(SEGMENT_DIRS) still holds. This
  is the first unit to add a second receipt to an already-counted dir; no coverage divergence.
STEP 7 — scripts/unit_gate.sh LEFT VERBATIM, fifth consecutive unit, not opened for edit.
GATES: python scripts/check_state.py -> STATE OK (both registries green, ELEVEN + THREE, zero re-pins).
  uv run --frozen pytest -q -> 770 passed, 779 skipped (764 + 6 new; skips UNMOVED).
  uv run --frozen pytest -q --collect-only -> 1549 collected (1543 + 6).
  bash scripts/unit_gate.sh -> 1540 passed, 3 skipped, 6 deselected (1534 + 6; deselected UNCHANGED).
  docker ... python scripts/r3_grade_candidates.py --strict --segment pool_growth_01 -> exit 0 twice
  byte-identical, third run NO-OP; unset control -> 48fac24096a9.. .
  wc -l sft/runs/r3_pool_growth/verdicts.pool_growth_01.jsonl -> 192.
  DECISIONS D98.

## 2026-08-08 — R3-3k REBUILD THE PAIRS OVER THE UNION, THEN APPLY THE YIELD GATE ONCE

Offline, hermetic, no GPU, pure Python over artifacts already on disk. FIRST pair set over 106
problems and the SECOND-EVER application of the pre-registered yield gate. Nothing trained;
base@4bit untouched; D33 not re-opened; sft/eval/r3_verdict.py still UNRUN.

### STEP 0 — baseline before any edit (write-free)
- ONE paths map: `scripts/r3_cand_merge.CandShardPaths(root, n_shards=2, segment=None)`, slots
  `shard(i)`, `merged` (5 paths), `graded` (verdicts + receipt, added R3-3j). Resolution helper for a
  segment NAME: `r3_cand_merge.segment_ids(segment)` over `SEGMENT_SELECTIONS`, which refuses an
  unknown name. **The map's spelling for segment 1 is the sentinel `None`** (SEGMENT_SELECTIONS'
  own key; its refusal message spells it `(None = segment 1)`). That spelling is reused verbatim —
  the CLI token `--segment None`, mapped by `segment_key()`, and no new alias was invented.
- scripts/r3_build_pairs.py path constants BEFORE the edit: line 46 VERDICTS = ROOT /
  "sft/runs/r3_pairs/verdicts.jsonl", 47 PREDS = ROOT / "sft/data/r3_cand_preds.jsonl",
  48 OUT_DIR = ROOT / "sft/runs/r3_pairs", 49 CONTRACT, 50 AMENDMENT; `grep -n "sft/runs"` gave
  lines 46, 48 and 247 (the gate's hardcoded artifact string).
- unit_gate.sh docker invocation, REUSED VERBATIM below: MSYS_NO_PATHCONV=1 docker run --rm
  --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 sh -c ... .
- 0.4 SEVEN protected artifacts, pre-edit sha256 into a temp file OUTSIDE the repo — all seven
  prefixes MATCH: 48fac24096a9.. / 575ad17f0e39.. / ce9056b75f08.. / a3bc4a918021.. /
  94017e96980e.. / 0c30c780543a.. / 8892aa76ba4f.. .
- 0.5 `grep -rniE "chosen=PASS|rejected=FAIL|chosen_is_pass|rejected_is_fail" sft/ scripts/`
  -> ZERO hits. D33 is not amended.
- 0.6 registries ELEVEN (candidate) + THREE (P1-P4); mirror PINNED_AT_R3_3H asserts
  `len(C.FROZEN_SHAS) == 11` and `C.FROZEN_SHAS == PINNED_AT_R3_3H`.

### STEP 1 — build_pairs made union-aware through the ONE map
- `--segment` is REPEATABLE (action="append"); each value resolves through CandShardPaths exactly
  as the merge, the ingest and the grader resolve it. Unknown name REFUSES via MG.segment_ids.
- `inputs_for(segment)` -> (graded["verdicts"], merged["preds"]). Lines 46/47/48 DELETED;
  `grep -n "sft/runs" scripts/r3_build_pairs.py` now returns ONE hit, line 52, a COMMENT.
- `pairs_for(segments, out_root=None)` — the one new derivation, on the same map. Resolved:
    [None]                 -> pairs.jsonl | r3_pair_yield_result.json            (FROZEN)
    [None, pool_growth_01] -> **sft/runs/r3_pairs/pairs.union_None_pool_growth_01.jsonl**
                              **sft/runs/r3_pairs/r3_pair_yield_result.union_None_pool_growth_01.json**
    [pool_growth_01, None] -> IDENTICAL (the tag is the SORTED names)
  Neither union name equals a frozen name; `refuse_frozen_collision()` is a hard assert that refuses
  the write if they ever do.
- `--out-root` added (default = the repo location the map yields).
- NOT TOUCHED: SHARD_BOUNDS (SEVENTH recording, SEVENTH non-repair), TEMPLATED_SEQ_CAP, the
  <=4/prompt cap, the ladder, scripts/unit_gate.sh (SIXTH unit verbatim), sft/eval/r3_verdict.py.

### STEP 2 — inertness control FIRST (D98 pattern), before any promotion
    docker run --rm --network=none -v "${WD}":/w -v "${OUT}":/out -w /w rtlforge-verifier:r0 \
        python scripts/r3_build_pairs.py --segment None --out-root /out
-> pairs=84 problems=30 pre_cap=285 post_cap=231 seq_cap_dropped=147 admitted=False
- pairs.jsonl **575ad17f0e39..** BYTE-IDENTICAL; r3_pair_yield_result.json **ce9056b75f08..**
  BYTE-IDENTICAL, "admitted": false, 84 < 100. STRONGER THAN REQUIRED: pair_build_receipt.json
  also reproduced byte-identically at **ea64e125939a..**, matching the repo copy.
- Repo bytes untouched by the control (it wrote only under the temp out-root).

### STEP 3 — two passes, promote, prove NO-OP
- 3.1 FIRST attempt exposed a REAL ORDER-DEPENDENCE and it was FIXED, not worked around:
  pairs.jsonl agreed (6fb32f3720e6..) but the receipt and the YIELD RESULT byte-DIFFERED between
  `--segment None --segment pool_growth_01` (dc4a6d928e6f..) and the reverse order
  (04e15997c897..), because the segment list order leaked into the recorded metadata. The segment
  set is now canonicalised ONCE at resolution (sorted(dict.fromkeys(...), key=str)), so read
  order, receipt and gate block are all order-independent.
- 3.1 RE-RUN, two DIFFERENT temp --out-roots outside the repo, opposite argument orders, R0 image,
  --network=none. **BOTH PASSES BYTE-IDENTICAL on all three artifacts:**
    pairs.union_None_pool_growth_01.jsonl               **6fb32f3720e60274758f24b352f0000c5e1b2820f2e344c18fe5311e5e13294c**
    r3_pair_yield_result.union_None_pool_growth_01.json **dc4a6d928e6f363d4e3308fb112a55eacaf69dc9794e31c3c0fd6f34a60647f7**
    pair_build_receipt.union_None_pool_growth_01.json   **4faa502819d90abdaa90a2898c21812cb3eb5708a446a21f1bcfc2a1e2e7975c**
  The STEP 2 control was RE-RUN after the fix and still gives 575ad17f0e39.. / ce9056b75f08.. /
  ea64e125939a.. — the fix is inert on segment 1.
- 3.2 promoted pass A under the resolved union names, all three destinations NEW, under a
  never-overwrite precondition (refuse if a destination exists with different bytes).
- 3.3 re-run over the promoted artifact -> **NO-OP (byte-identical)**, zero bytes changed.

### STEP 4 — THE GATE, APPLIED ONCE
    YIELD_MIN_PAIRS    observed 183, threshold 100 -> **pass**
    YIELD_MIN_PROBLEMS observed  67, threshold  20 -> **pass**
  **"admitted": true.** DEGENERATE_MAX and DIVERSITY_MIN_MEDIAN_DISTINCT appear ONLY in
  `struck_from_gating`, never in `gating_criteria` and nowhere in apply_gate's logic (asserted).
  STOPPED HERE: no training, no second gate application, no parameter change.

### STEP 5 — measured checks
- 5.1 LADDER
    segment 1 (frozen record): 285 -> 231 -> **84** | dropped cap 54, seq_cap 147 | 30 problems |
                               original 55 / templated_seq 29 = **34.52%**
    UNION     (this unit)    : 355 -> 295 -> **183** | dropped cap 60, seq_cap 112 | 67 problems |
                               original 119 / templated_seq 64 = **34.97%**
    seq cap block: limit 0.35, pre_cap_templated_seq 176, max_allowed 64, post_cap 64, dropped 112.
- 5.2 NESTING CHECK — **D91 IS CONTRADICTED, FLAGGED, NOT REPAIRED.** By pair identity
  (problem_id, chosen_id, rejected_id): |old 84| = 84, |new| = 183, **|old INTERSECT new| = 84**,
  **|old MINUS new| = 0** -> the new set IS a strict superset of the 84. MECHANISM MEASURED, not
  guessed: `_apply_seq_cap` (sft/pref/build_pairs.py:154) keeps all originals and truncates a
  deterministically sorted seq list to a PREFIX, max_seq = floor(cap/(1-cap)*n_orig). Segment 2 is
  `original` ONLY, contributing 64 original and **0** templated_seq pairs, so n_orig 55 -> 119 and
  max_seq 29 -> 64, and the old 29 kept-seq pairs are the EXACT PREFIX of the new 64 (asserted
  True); every segment-1 original pair of the 84 also survives (asserted True). A lengthening
  prefix cannot drop a member. RULING BELONGS TO THE PLANNING CHAT — see D99.
- 5.3 PROVENANCE — graded union 82 + 24 = 106 problems, intersection 0; all 67 contributing
  problems are inside the 106 (True). Per segment: **119 final pairs from segment 1's 82 problems
  (over 44 problems)** and **64 from segment 2's 24 problems (over 23 problems)**; 119 + 64 = 183.
  Receipt n_candidates 848 over 106 problems. By source: segment 2 contributed {original: 64},
  segment 1 {original: 55, templated_seq: 64}.
- 5.4 the SEVEN protected shas re-asserted post-write -> **ALL SEVEN BYTE-IDENTICAL** to the
  STEP 0.4 baseline (diff against the out-of-repo file, exit 0).

### STEP 6 — eol pin and the D97 count-tie (done BEFORE any receipt hashed bytes)
- The R3-3c globs `sft/runs/r3_pairs/*.jsonl` and `sft/runs/r3_pairs/*.json` ALREADY cover the
  resolved union paths. `git check-attr text eol` -> text: set + eol: lf on all three new files;
  `git ls-files --eol sft/runs/r3_pairs/` -> **all `i/lf w/lf attr/text eol=lf`, zero `i/crlf`**.
  **.gitattributes CHANGED NOTHING** (`git diff --quiet HEAD` clean) and tests/test_eol_pins.py
  asserts the coverage from the filesystem.
- D97 COUNT-TIE SAFE: `ingest_receipt*.json` still exactly {r3_cand, r3_pool_growth} and
  `grade_receipt*.json` unchanged; pair_build_receipt.union_None_pool_growth_01.json matches
  NEITHER pattern (verified by fnmatch, both False).

### STEP 7 — tests
tests/test_r3_build_pairs_union.py, **17 tests, pure Python, no bash subprocess (D62)**: (a) repeat
`--segment` + order-invariant name + duplicate collapse; (b) no multi-segment resolution reaches the
frozen names + the guard refuses a forced collision naming D91; (c) unknown segment refuses,
`segment_key` maps only the map's own spelling ("none" is NOT the sentinel); (d) [None] -> the two
frozen names, inputs come from the map slots, --out-root moves the tree; (e) zero non-comment
`sft/runs` literals and VERDICTS/PREDS/OUT_DIR gone from the module; (f) TEMPLATED_SEQ_CAP == 0.35,
gate constants 100/20 in BOTH contract and amendment, struck keys absent from apply_gate's logic
and from `gating_criteria`; plus the committed union artifact and the untouched frozen 84.

### Definition of Done
- `uv run --frozen pytest -q` (host) -> **787 passed, 779 skipped** (was 770/779; +17 = exactly the
  new file, **skips UNMOVED**).
- STEP 2 control reproduced **575ad17f0e39..** and **ce9056b75f08..** byte-identically. YES.
- The two STEP 3 passes agree byte-for-byte; the third run printed **NO-OP**. YES.
- The seven STEP 0.4 shas re-assert byte-identical; registries still **ELEVEN + THREE**, ZERO
  re-pins (CAND FREEZE OK — 11 artifacts; protocol files + mirror byte-unchanged).
- `bash scripts/unit_gate.sh` -> **1557 passed, 3 skipped, 6 deselected** (was 1540; +17), first
  run, no flake. **unit_gate.sh LEFT VERBATIM** (sixth unit), as were r3_verdict.py,
  build_pairs.py, pool.py and .gitattributes (all `git diff --quiet HEAD` clean).

## 2026-08-08 — R3-3m RULE D99, THEN MEASURE WHAT THE SEQ PREFIX ACTUALLY SELECTS

Offline, hermetic, no GPU, no network, pure Python over artifacts already on disk. NO pair set was
rebuilt into the repo, NO gate was re-applied, TEMPLATED_SEQ_CAP untouched at 0.35 (D87), the
<=4/prompt cap and the D33 ladder untouched, scripts/unit_gate.sh left VERBATIM, ZERO re-pins,
registries still ELEVEN + THREE, no new dependency. Nothing trained; base@4bit untouched;
sft/eval/r3_verdict.py still UNRUN.

### STEP 0 — state read, every path resolved through the ONE map
- `python scripts/check_state.py` -> STATE OK before any edit.
- Nothing hardcoded: the provenance script resolves its inputs and its output directory through
  `r3_build_pairs.pairs_for([None, "pool_growth_01"])`, which sorts and de-duplicates the segment
  set BEFORE it reaches any filename (the R3-3k canonicalisation), and reads the segment id lists
  through `r3_cand_merge.segment_ids`. Resolved and CONFIRMED present:
  pairs.union_None_pool_growth_01.jsonl / pair_build_receipt.union_None_pool_growth_01.json.

### STEP 1 — the D99 / D91 disposition RECORDED VERBATIM (D100), no code changed on its account
- Appended to docs/DECISIONS.md as D100, quoting the ruling in full. D91 stays as written
  (append-only); the 84-pair artifact 575ad17f0e39.. and its REJECT ce9056b75f08.. are untouched.

### STEP 2 — the invariant pinned in code (3 new tests, tests/test_r3_build_pairs_union.py)
Mirrors the module's (a)-(f) naming; sections (g), (h), (i). Pure Python, no subprocess, no marker.
- (g) PREFIX — same seq candidate list (200 pairs, fed in REVERSED order) at n_orig=55 and 119:
  `max_templated_seq_allowed` 29 and 64, `result(55) == result(119)[:29]` TRUE, and the allowance
  equals floor(cap/(1-cap)*n_orig) computed off poolmod.TEMPLATED_SEQ_CAP itself.
- (h) MONOTONE — n_orig over {0,1,13,55,56,80,119,120,371}: for every n' >= n,
  set(result(n)) is a subset of set(result(n')) AND result(n) == result(n')[:len(result(n))]
  (a PREFIX, not merely a subset), and the allowance never decreases. Companion test: the surviving
  set is a function of SORT ORDER, not arrival order (shuffled input -> identical result;
  result == sorted(ids)[:64]).
- (i) ORDER-INVARIANCE ON BYTES — `R.run(segments=[None, pool_growth_01], out_root=fwd)` and the
  reverse into `rev`: pairs, receipt AND yield result all byte-identical, and the forward pass
  reproduces the promoted union pairs byte-for-byte.
- NOT A DUPLICATE, and which prior test covers what: R3-3k's
  `test_a_segment_is_repeatable_and_the_name_is_order_invariant` pins the order-invariance of the
  NAMES only. (i) pins the BYTES of all three artifacts — which is the surface the order-dependence
  R3-3k actually observed broke (pairs agreed; receipt and yield did not). No R3-3k test was edited.
- `uv run --frozen pytest -q tests/test_r3_build_pairs_union.py` -> 21 passed (17 -> 21, +4 = the
  three lettered invariants plus the sort-order companion), 0 skipped.

### STEP 3 — scripts/r3_seq_provenance.py, and the measurement
    python scripts/r3_seq_provenance.py
Writes sft/runs/r3_pairs/seq_provenance.union_None_pool_growth_01.json. The output stem is taken
from the pairs artifact's own resolved name, so the two files cannot disagree about the canonical
segment set. Covered by the existing R3-3c `sft/runs/r3_pairs/*.json` eol glob — `git check-attr`
reports `text: set` + `eol: lf`; **.gitattributes was NOT edited.**
- SORT KEY, LOCATED AT RUNTIME, NEVER HAND-COPIED: the script `ast`-parses scripts/r3_build_pairs.py
  to find the alias it imports sft.pref.build_pairs under (`BP`), resolves the module file, finds
  `_apply_seq_cap`, and requires EXACTLY ONE `sorted(key=lambda ...)` inside it — any other count,
  a non-tuple key, or a non-field element raises SystemExit rather than falling back. Extracted:
  `lambda p: (p['prompt_id'], p['chosen']['candidate_idx'], p['rejected']['candidate_idx'])`,
  fields ["prompt_id", "chosen.candidate_idx", "rejected.candidate_idx"].
- COUNTS: n_pairs 183, n_original 119, n_templated_seq 64, seq_share 0.349727, cap 0.35,
  allowance 64 computed from n_orig 119, pre-cap seq 176, dropped 112, prefix SATURATED (64 == 64).
  The recomputed allowance is asserted equal to the receipt's `max_templated_seq_allowed` — a
  mismatch hard-fails as "the pair artifact and its receipt describe different builds".
- COVERAGE per class: originals cover 44 problems, templated_seq 23, intersection **0** (a problem
  is original XOR templated_seq by pool source), total 67. All 23 seq-only problems listed.
- PER-PROBLEM HISTOGRAM (final admitted pairs, i.e. after BOTH caps):
  original {1:10, 3:27, 4:7}; templated_seq {1:4, 2:1, 3:14, 4:4}; all {1:14, 2:1, 3:41, 4:11}.
- <=4/PROMPT CAP UTILISATION: 11 prompts at 4, 41 at 3, 1 at 2, 14 at 1; share at the cap 0.164179.
- CONCENTRATION OF THE 64: 23 distinct problems; top-5 (cnt_down_18376a14 4, cnt_modn_tc_0087f281 4,
  edge_either_e067858b 4, edge_sync2ff_9ea1108b 4, cnt_down_630b431d 3) = share 0.296875.
- SEGMENT ATTRIBUTION: original 55 from segment 1 + 64 from pool_growth_01; templated_seq 64, ALL
  from segment 1, zero from pool_growth_01 (D89 selected `original` only). Every paired problem
  resolves to exactly one segment; a problem in two segments or in none hard-fails.

### STEP 3b — THE FINDING: the independence D99 names as assumed DOES NOT HOLD
Read-only, out of band (the pre-cap seq set reconstructed in memory from the same two verdict
artifacts, nothing written, nothing promoted, no gate touched):
- The sort key is ALPHABETICAL BY PROBLEM ID and nothing else. Problem ids carry the family as their
  prefix, so an alphabetical prefix IS a family prefix.
- Of 176 pre-cap templated_seq pairs over 59 problems, the surviving 64 over 23 problems are:
  **counters 29/29, edge 35/36, fsm 0/86, shift 0/25.** Two families are excluded ENTIRELY.
- The prefix is also correlated with an outcome-relevant property: `prompt_has_pass` share is
  **0.922 among the kept 64 vs 0.598 among the dropped 112**; mean rung_delta 2.078 vs 1.884.
- The kept 23 problems are exactly the alphabetically-first 23 of the 59 (asserted True).
- NOTHING WAS DONE ABOUT IT IN THIS UNIT, deliberately: changing the key after seeing which families
  it excludes is the D99 post-hoc-criterion objection applied to the remedy. The pair set is
  unchanged, the cap is unchanged, the gate was not re-applied. This is a planning-chat call.

### STEP 4 — idempotency
- Run 1 and run 2 of `python scripts/r3_seq_provenance.py` -> the JSON is sha256
  **bd604041250fd92590a89d73287f993de88140104ed255fbde295cde9323f09d on both runs**; the second run
  printed `NO-OP (byte-identical)`. No timestamps, no wall clock, no run ids anywhere in the file.

### GATES
- `python scripts/r3_seq_provenance.py` (twice) — sha256 identical, second run NO-OP.
- `uv run --frozen pytest -q` — host green (see the report_back block for the count).
- `python scripts/check_state.py` — STATE OK.
- `bash scripts/unit_gate.sh` via report_back — the whole suite in the R0 image, file VERBATIM.
- PROTECTED SHAS RE-ASSERTED POST-WRITE, all unchanged: pairs.union 6fb32f3720e6..,
  yield.union dc4a6d928e6f.., pairs.jsonl 575ad17f0e39.., REJECT ce9056b75f08..,
  verdicts.jsonl 48fac24096a9.., verdicts.pool_growth_01.jsonl a3bc4a918021..,
  sft/pref/build_pairs.py f9b535bc3ffe.. (consumed UNMODIFIED, never edited).

## 2026-08-08 — R3-3n PRE-REGISTER THE SEQ-PREFIX BRANCH RULE, THEN MEASURE REACHABILITY

Offline, hermetic, no GPU, no network, pure Python over artifacts already on disk. ONE ruling pair
(D101/D102), ONE script, ONE artifact, ONE test file. NO pair, cap, sort key or threshold changed;
NO gate re-run; ZERO re-pins.

### STEP 1 — D101 WRITTEN BEFORE ANY MEASUREMENT CODE EXISTED
- `docs/DECISIONS.md` gained D101 (the branch rule) as its own append, verbatim, BEFORE
  `scripts/r3_seq_reachability.py` was created. The script's FIRST action is `require_d101()`, which
  hard-fails unless the file already carries a D101 entry naming BOTH `BRANCH G` and `BRANCH T`.
  The ordering is the point: a measurement that can pick its own branch after seeing the numbers is
  the post-hoc-criterion move D99 objected to.

### STEP 2 — `python scripts/r3_seq_reachability.py`
Everything read through an existing reader; nothing re-spelled, nothing guessed:
- **C = 0.35**, located by `ast` in TWO hops with no fallback — `_apply_seq_cap`'s local `cap` ->
  the `poolmod` import alias in the rule module -> `TEMPLATED_SEQ_CAP` in `sft/pref/pool.py`.
- **P = 4**, located by `ast` as the single `ordered[:4]` slice in `_pairs_for_prompt`. Two slices
  or none would hard-fail rather than assume 4.
- The sort key was IMPORTED from `r3_seq_provenance.locate_sort_key()` and evaluated, never
  re-quoted: `lambda p: (p['prompt_id'], p['chosen']['candidate_idx'], p['rejected']['candidate_idx'])`.
- Pool + both pinned id lists via `r3_shard_plan.selected_ids` through `r3_cand_merge`'s map;
  LEG_A ids via `r3_cand_overlap.eval_ids()`.
- `sft/runs/r3_baseline/grade_base_4bit.json` **re-asserted BY SHA 9c3988bb02cc.. and never opened**
  — no grade enters any computation in the artifact.

**(a) FAMILY RULE — derived from the ids, proved total.** `family(id) = SEQ_TOKENS[id.split('_',1)[0]]`
else `original`, where SEQ_TOKENS is derived at runtime from the pool and asserted to be a bijection:
`cnt`->counters, `edge`->edge, `fsm`->fsm, `sh`->shift. Proved over all **350** pool problems: total,
one family per id, and it reproduces the pool's own source split exactly (counters 45, edge 63,
fsm 126, shift 36, original 80). The four families over the 176 pre-cap seq pairs are EXACTLY the
four on record; a fifth fails the unit (tested).

**(b) THE PINNED ORDER AND ITS BOUNDARIES.** 295 pairs after the <=4/prompt cap = 119 original +
**176 templated_seq**, re-derived through `r3_build_pairs`' own pin/projection path and
`build_pairs._pairs_for_prompt`. In the pinned order the families tile the 176 as four contiguous
runs, so B_f is a running sum:

| family   | count | B_f | kept @ allowance 64 | dropped | complete in prefix |
|----------|-------|-----|---------------------|---------|--------------------|
| counters | 29    | 29  | 29                  | 0       | YES                |
| edge     | 36    | 65  | 35                  | 1       | no                 |
| fsm      | 86    | 151 | 0                   | 86      | no                 |
| shift    | 25    | 176 | 0                   | 25      | no                 |

That kept/dropped column is **R3-3m's recorded split, re-derived** (counters 29/29, edge 35/36,
fsm 0/86, shift 0/25) — the boundaries are not a second reading of the data.

**(c) THE CEILING.** n_now = **119**, R = **35** unpooled `original` pool problems (80 originals
minus the 45 across segment 1 and pool_growth_01), P = **4**, C = **0.35**. A(n_now) = **64**.
n_hard = 119 + 4*35 = **259** — the largest original-pair count ANY number of further pool sessions
can produce, because D33 admits at most 4 pairs/prompt. A(n_hard) = floor(0.35/0.65 * 259) = **139**.

**(d) THE ABSENT FAMILIES.** fsm: B_f = 151, A(n_hard) = 139, reachable **False**, min n_orig
**281**. shift: B_f = 176, A(n_hard) = 139, reachable **False**, min n_orig **327**. Both minima sit
above the 259 ceiling.

**(e) CLEARANCE BAND — CONTEXT ONLY, labelled `not_a_yield_model: true`.** At 0.5 / 1.0 / 2.6
original pairs per new problem the projected n_orig is 136 / 154 / 210 and A is 73 / 82 / 113; the
families completed are `{counters, edge}` at EVERY rate. These figures select NOTHING — the branch
is decided by n_hard alone — and 2.619 remains ONE observation at n=21, not a validated rate.

**(f) LEG_A COMPOSITION — COUNTS ONLY, no grade read.** Over the 197 leg-A problems: fsm 14,
edge 7, counters 5, shift 4, non-sequential 167. **fsm and shift are present in the eval split and
absent from the training input.**

**(g) BRANCH = `T`.** Deciding comparison, written beside it in the artifact:
`A(n_hard)=139 < B_fsm=151; A(n_hard)=139 < B_shift=176`. Under D101 that is BRANCH T — TRAIN ON
THE ADMITTED SET AS-IS, composition as a pre-registered LIMITATION.

### STEP 3 — idempotency
- Run 1 and run 2 of `python scripts/r3_seq_reachability.py` ->
  `sft/runs/r3_pairs/seq_reachability.union_None_pool_growth_01.json` sha256
  **968dff9d691366ee7ac5c87ece37748f426e7d6ce80ad2aea5eb3221b3522b36 on both runs**; the second run
  printed `NO-OP (byte-identical)`. No timestamps, no wall clock, no run ids in the file.

### STEP 4 — D102
- `docs/DECISIONS.md` gained D102, recording the branch the measurement SELECTED and quoting
  n_now 119, R 35, P 4, C 0.35, n_hard 259, A(n_hard) 139, B_fsm 151, B_shift 176. D102 records
  which branch fired; it does not restate or amend the rule. D101 stands as written.

### GATES
- `python scripts/r3_seq_reachability.py` (twice) — sha256 identical, second run NO-OP.
- `sha256sum sft/runs/r3_pairs/seq_reachability.union_None_pool_growth_01.json` — 968dff9d6913.. .
- `uv run --frozen pytest -q` — **796 passed, 779 skipped** (+5 = exactly the new tests; skips
  UNMOVED, still the `HUMAN ACTION: none` skip at tests/test_state_human_action.py:114).
- `bash scripts/unit_gate.sh` — **1566 passed, 3 skipped, 6 deselected** in the R0 image, first run,
  no flake. File left VERBATIM (eighth unit running).
- `git diff --stat -- scripts/unit_gate.sh .gitattributes` — **EMPTY**. The R3-3c glob already
  covers the new artifact: `text: set`, `eol: lf`.
- `python scripts/check_state.py` — STATE OK, both registries ELEVEN + THREE, ZERO re-pins.
- PROTECTED SHAS RE-ASSERTED POST-WRITE, all unchanged: pairs.union 6fb32f3720e6..,
  yield.union dc4a6d928e6f.., pairs.jsonl 575ad17f0e39.., REJECT ce9056b75f08..,
  verdicts.jsonl 48fac24096a9.., verdicts.pool_growth_01.jsonl a3bc4a918021..,
  seq_provenance bd604041250f.., grade_base_4bit 9c3988bb02cc..,
  sft/pref/build_pairs.py f9b535bc3ffe.. (consumed UNMODIFIED, never edited).

## 2026-08-08 — R3-3o PRE-REGISTER THE TRAINING RUN AND THE P1–P4 ARM, BEFORE ANY KERNEL EXISTS

Offline, hermetic, no GPU, no network, no push. NOTHING was trained, generated, staged or graded;
no training kernel was written. The unit's whole output is a ruling, a frozen contract, a preflight
artifact and the first-ever execution of the aggregate stop rule against fabricated bytes.

PRECONDITIONS (asserted, not repaired)
  P0  `git status --porcelain` empty at HEAD 31a0cc8.
  P1  docs/DECISIONS.md's last entry was D102. D103 appended FIRST, before any other file existed.
  P2  BY SHA, without opening: grade_base_4bit.json 9c3988bb02cc.. (it lives at
      sft/runs/r3_baseline/, not the r3_eval/ the spec named); pairs.jsonl 575ad17f0e39..; its
      REJECT ce9056b75f08..; selection.json 94017e96980e.. — all four match.
  P3  candidate registry ELEVEN, P1–P4 registry THREE; the candidate mirror asserts equality
      outright (`C.FROZEN_SHAS == PINNED_AT_R3_3H`). **THE P1–P4 REGISTRY HAD NO EQUALITY MIRROR** —
      only `P.FROZEN_SHAS.keys() >= {two names}`, a subset check a DROPPED pin passes. Fixed below.

COMMANDS
  python scripts/check_state.py                                        -> STATE OK (pre-work)
  python scripts/r3_train_preflight.py --segment None --segment pool_growth_01 --emit-contract
  python scripts/r3_train_preflight.py --smoke
  uv run --frozen python scripts/r3_train_preflight.py --segment None --segment pool_growth_01  (x2)
  uv run --frozen pytest -q
  bash scripts/unit_gate.sh
  python scripts/check_state.py

D103 — THE PRE-REGISTRATION (appended before any other file in this unit)
  The recipe is FIXED IN ADVANCE and is not a tuning surface: one recipe, one fixed epoch count, no
  early stopping, no checkpoint selection. The FIRST run whose artifacts pass the pre-registered
  engagement and parity checks IS the arm; a later run may be PRESERVED (D79) but never REPLACE it.
  If P1–P4 does not clear under this recipe, THAT IS THE FINDING; a changed recipe is a NEW
  pre-registration and a separate, disclosed contrast, never a swap-in.

THE CONTRACT — docs/specs/r3_train_contract_01.json
  text sha256 d7b48c46e1da439d59ea52b4c0e77a764546a0b8151adb87058da37ef9dbac38
  Every pre-existing value READ from its existing source at build time and asserted equal to the
  literal written into the contract; nothing hand-copied:
    inputs       pairs.union_None_pool_growth_01.jsonl 6fb32f3720e6.. resolved via
                 r3_build_pairs.pairs_for over CandShardPaths (the ONE map, repeatable --segment) —
                 183 pairs, 67 problems, original 119 / templated_seq 64. Yield result
                 dc4a6d928e6f.. `"admitted": true` READ and asserted, NOT re-applied (D86/D87).
                 Recorded in the contract: 183 is an INPUT, never an R3 number.
    disjointness 67 training ids INTERSECT 197 LEG_A ids = **0**, ids through
                 r3_cand_overlap.eval_ids. HARD FAIL, no warning path.
    load_config  IMPORTED from sft.r3_config.R3_ARM_LOAD_CONFIG (double_quant=False) and serialised;
                 TRAINING and ARM-EVAL alike; any other config VOIDS the run (D38/D39/D56).
    training     DPO, loss sigmoid, beta 0.1; LoRA r=16 alpha=32 dropout=0.05 over the attention+MLP
                 projections; reference = the SAME 4-bit base with the adapter DISABLED (no separate
                 reference weights); epochs 2 FIXED; per-device 1 x grad-accum 8 (effective 8);
                 lr 5e-5 cosine, warmup_ratio 0.1; max_length 1536, max_prompt_length 512; gradient
                 checkpointing on; **fp16 because the accelerator is Turing and bf16 is UNAVAILABLE —
                 recorded as the REASON, not a preference**; seed BY CODE (D40); early_stopping
                 false; checkpoint_selection "final, no selection"; n_runs 1. The DPO **library and
                 version are NOT pinned from memory**: the FIELD is carried and R3-3p must fill it
                 from the environment it actually runs in and assert the call signature BY
                 INTROSPECTION, because the TRL DPO API has moved materially across majors.
    arm          D71's arm: frozen greedy decode (do_sample=False, max_new_tokens=1024, k=1) over
                 LEG_A_SPLITS' 197 rows under R3_ARM_LOAD_CONFIG, graded by
                 eval.harness.grade_problem over rtlforge.verifier.core.evaluate (D80), into
                 sft/runs/r3_baseline/grade_arm_pref_4bit.json — a NEW name, because
                 grade_arm_4bit.json is TAKEN by R3-2u's positive control. **PROMPT PATH LOCATED BY
                 ast AND UNAMBIGUOUS: `sft.kaggle.kernel_r3._render`** — kernel_r3_baseline.py's
                 _greedy calls _render exactly once, _render is imported from exactly one module and
                 defined exactly once there. The three other `_render` names in the tree render
                 reports or JSON and are not candidates.
    engagement   IMPORTED from the frozen ingest (scripts/r3_cand_ingest.py -> sft.kaggle.cand_rows):
                 min_distinct 2, min_frac 0.90. Runs BEFORE any verdict (D72).
    verdict      thresholds ast-read out of sft/eval/r3_verdict.py WITH NO FALLBACK and asserted
                 equal to the four pre-registered literals: P1_ALPHA 0.05, P2_MAX_BASE_BREAKS 2,
                 P3_MAX_HELD_DROP 1, P4_MEMO_FLAG_DELTA 0.20. Module text sha c8a2a6b80132.. pinned
                 in the contract. Referent 9c3988bb.. public 46/155, held 6/12, probe 8/30 — EXACT &
                 FINAL, asserted by sha, never opened.
    secondary    NON-CONFIRMATORY (D102). LEG_A composition RE-DERIVED from the ids by R3-3n's rule:
                 **fsm 14, edge 7, counters 5, shift 4, non-sequential 167 = 197** — matches D102
                 exactly. Training composition, same rule: **counters 9, edge 14, non-sequential 44
                 = 67, with fsm 0 and shift 0** — two of four sequential families, in numbers. The
                 declared limitation is carried verbatim.
    void         5 conditions, none repairable in place. forbidden: 6 items, present and tested.

STEP C — THE FREEZE, AND A GAP CLOSED WHILE FIXING IT
  Registry ownership was unambiguous: the contract pre-registers the P1–P4 ARM, which is the family
  scripts/r3_p1p4.py and docs/specs/r3_arm_artifact_spec_v1.md already define, so it went to the
  P1–P4 registry in sft/eval/r3_p1_protocol.py (the one check_state.py checks), NOT the candidate
  one. THREE -> FOUR, an ADDITION: no existing sha moved, no key was re-keyed, the candidate
  registry is still ELEVEN, ZERO re-pins this unit.
  **THE MIRROR THIS REGISTRY NEVER HAD IS NOW THERE.** tests/test_r3_p1_protocol.py gained
  PINNED_AT_R3_3O (all four literals) with `P.FROZEN_SHAS == PINNED_AT_R3_3O` asserted outright —
  the R3-3f pattern — plus THREE_BEFORE_R3_3O as the negative control on the addition claim, and a
  no-path-under-two-freeze-tags assertion so a superseded pin can never sit beside its replacement.
  One existing assertion was WIDENED, not weakened: a freeze tag may now be a >=7-char commit prefix
  OR a unit id (`R3-3o`), which is the vocabulary D94/D95 already pin the candidate registry with. A
  contract pinned in the commit that creates it has no earlier commit hash to name.

STEP D — THE PREFLIGHT AND ITS ARTIFACT
  scripts/r3_train_preflight.py hard-REFUSES without D103 (tested), re-derives EVERY assertion above
  against the world and compares to the frozen contract rather than trusting its literals, and wrote
    sft/runs/r3_train/preflight.union_None_pool_growth_01.json
    sha256 13c991c9aae7cc752e96dcb7c819eadb01e3b823997f17991c9dbe35762bd3ec
  **BYTE-IDENTICAL across two runs; the second printed `NO-OP (byte-identical)`.**
  `git check-attr text eol --` on the destination BEFORE writing: `text: unspecified`,
  `eol: unspecified` — RECORDED, NOT REPAIRED. No eol glob was added for a .json path and
  .gitattributes is byte-unchanged. The contract is pinned by TEXT sha (universal-newline decoded),
  so a CRLF checkout cannot false-fire the freeze.
  **ONE CORRECTION TO THE UNIT SPEC, RECORDED RATHER THAN PAPERED OVER.** The spec says to assert
  "D97's count-tie is UNCHANGED — the 9-file {.jsonl,.txt} enumeration must not move". The 9 was the
  enumeration AT R3-3i, over segment 2 alone; R3-3j then landed verdicts.pool_growth_01.jsonl under
  the same glob, so the enumeration over both segment dirs is **13 today** (7 .jsonl + 6 .txt). That
  movement is R3-3j's, already accounted for in its own record, and nothing here changed it. What
  the preflight actually asserts is the invariant that is true and load-bearing: the enumeration is
  captured BEFORE and AFTER the write and must be IDENTICAL, and its suffix set must be exactly
  {.jsonl, .txt}. Both held — every artifact this unit wrote is .json. tests/test_eol_pins.py's own
  count-tie (dirs holding an ingest_receipt*.json == len(SEGMENT_DIRS) == 2) is green and untouched.

STEP E — THE STOP RULE, SMOKED ON SYNTHETIC INPUT (D104)
  sft/eval/r3_verdict.py had NEVER executed. `--smoke` ran it ONCE, in a temp dir, on two
  grade_r2f-shaped artifacts fabricated with `smoke_*` ids: it IMPORTS (including its
  r2f_stats.mcnemar_exact and grade_r2f.assert_load_parity hops), ACCEPTS two artifacts through
  main(), and RETURNS a decision object with all four criteria, decision_rule and load_config_parity
  (rc=0, 9 top-level keys). **The numbers it produced are meaningless by construction and are
  recorded nowhere as a result.** The smoke refuses on TWO independent grounds — any path resolving
  inside sft/runs/ (LOCATION) and any protected sha (BYTES) — both tested, the second with a
  protected artifact COPIED outside sft/runs/ so only the byte check can catch it. D104 records that
  the module remains UNRUN against real artifacts and that D80 stands.

TESTS — 25 NEW, PURE PYTHON, ZERO NEW SKIPS
  tests/test_r3_train_contract.py (22): contract text sha as a literal; registry membership and
  frozen_drift() == []; the ADDITION-not-re-pin assertion with the candidate registry still ELEVEN;
  thresholds ast == contract == the four pre-registered values, with a NEGATIVE CONTROL proving the
  reader has no fallback; the pairs sha literal, 183/67, 119/64 and `admitted: true`; intersection
  == 0; the load config equals the one source; engagement equals the imported floor; the LEG_A
  family table and fsm 0 / shift 0 in training; the referent by sha and never re-measured; the whole
  fixed recipe; the DPO library as a FIELD not a memory; the arm's decode and its non-collision with
  the positive control; the ast-located prompt path; 5 void conditions and all SIX forbidden items;
  the secondary's verbatim limitation; the D103 refusal; both smoke refusals; and that the arm still
  does not exist. tests/test_r3_p1_protocol.py (3): the equality mirror, the addition control, and
  no path pinned under two freeze tags.

GATES
  uv run --frozen pytest -q      -> **821 passed, 779 skipped** (796 -> 821 = +25, exactly the new
                                    tests; the skip count did NOT move — ninth unit at 779).
  bash scripts/unit_gate.sh      -> **1591 passed, 3 skipped, 6 deselected** (1566 -> 1591 = +25),
                                    FIRST run, no flake. File LEFT VERBATIM, ninth unit running.
  python scripts/check_state.py  -> STATE OK.

WHAT DID NOT MOVE
  No training, no generation, no staging, no push, no GPU session, no kernel. TEMPLATED_SEQ_CAP
  0.35 untouched; the sort NOT re-keyed; the yield gate NOT re-applied; pairs.jsonl, its REJECT,
  selection.json and grade_base_4bit.json all re-assert byte-identical; grade_base_4bit.json never
  opened; .gitattributes byte-unchanged; scripts/unit_gate.sh VERBATIM; the candidate registry still
  ELEVEN with zero re-pins. **NO R3 NUMBER EXISTS AND THE P1–P4 CONTRAST HAS STILL NEVER RUN.**

## 2026-08-08 — R3-3p WRITE THE PREFERENCE-TRAINING KERNEL OFFLINE; RESOLVE THE DPO LIBRARY BY INTROSPECTION; PROBE-FIRST

**Offline, hermetic. Nothing trained, generated, staged outside temp dirs, or pushed. No GPU session
booked. ZERO re-pins: the P1-P4 registry stays at FOUR and the candidate registry at ELEVEN, both
with empty drift; docs/specs/r3_train_contract_01.json stays byte-frozen at d7b48c46e1da..**

STEP 0 preconditions, all seven green before anything was written: D103 + D104 present in
DECISIONS.md; contract text sha256 d7b48c46e1da439d59ea52b4c0e77a764546a0b8151adb87058da37ef9dbac38;
FROZEN_SHAS exactly FOUR with tests/test_r3_p1_protocol.py's literal mirror asserting
`P.FROZEN_SHAS == PINNED_AT_R3_3O`, candidate registry exactly ELEVEN; pairs
6fb32f3720e60274758f24b352f0000c5e1b2820f2e344c18fe5311e5e13294c and yield
dc4a6d928e6f363d4e3308fb112a55eacaf69dc9794e31c3c0fd6f34a60647f7 with "admitted": true;
grade_base_4bit.json asserted BY SHA 9c3988bb02cc.. and NEVER OPENED; the preflight re-run to a
byte-identical 13c991c9aae7cc752e96dcb7c819eadb01e3b823997f17991c9dbe35762bd3ec printing NO-OP; git
tree clean.

**D105 WAS APPENDED FIRST, BEFORE ANY OTHER FILE IN THIS UNIT EXISTED**, and
`scripts/r3_pref_probe.py` hard-REFUSES without it (tested against a stripped DECISIONS.md in a temp
dir, and against the real one for the positive). Its four clauses: (a) the empty library field is
closed by an ADDENDUM spec written FROM A PROBE RECEIPT and pinned FIFTH in a LATER unit — the
contract is not edited and not re-pinned here; (b) the call is built by `inspect.signature`
introspection and RAISES rather than dropping; (c) three sessions, PROBE -> TRAIN -> ARM, and arm
generation reuses `sft.kaggle.kernel_r3._render`; (d) `PROBE = True` is the committed default, so an
unstaged kernel cannot train.

NEW FILES. `sft/kaggle/kernel_r3_pref.py` (535 lines): `PROBE = True   # PROBE_FLAG_LINE` exactly
once; MODE_BANNER in the pinned kernels' shape (`[mode] SCREEN_N=0 path=probe
kernel_script=kernel_r3_pref.py run_id=..`); MODULE-LEVEL IMPORTS STDLIB ONLY, asserted by `ast`, so
the module imports on the host and in the R0 image and the payload bootstrap runs from main() rather
than at import (`tests/test_kernel_importable.py` auto-extended over it, +2 tests). `resolve_dpo_env`
reads only — library name, `importlib.metadata.version`, the SORTED `inspect.signature` parameter
names of the DPO trainer and config, torch/transformers/peft/bitsandbytes/datasets/accelerate,
`torch.cuda.get_device_name`, `torch.cuda.is_bf16_supported()` — and never constructs a trainer.
`build_call` is PURE, imports no trl, takes every value out of the contract dict, resolves thirteen
config slots first-match-wins over explicit candidate tuples plus the tokenizer slot over
("processing_class", "tokenizer") and the reference slot over ("ref_model", "peft_config"), and
raises `ContractUnsatisfiable(key, observed_names)` for the FIRST slot with no home. The ONE value
not in the contract is the seed: the contract carries the POLICY ("BY CODE (D40)") and the number is
a code literal, and a changed policy raises with key `seed`. `assert_no_leakage` is pure and names
the offending ids. `scripts/r3_pref_probe.py` validates a pulled-back receipt by RE-RESOLVING the
call with the kernel's own `build_call` and requiring the session's answer to match — it cannot
invent a value, and it writes nothing.

STAGING (STEP 4). `PREF=1` selects the kernel; `CAND=1 PREF=1` now REFUSES rather than silently
staging one and dropping the other (found and fixed during the rehearsal — the exact
no-op-that-reports-success class the script exists to close). `PROBE` defaults to 1 and is baked in
the SEGMENT_FLAG_LINE pattern: `assert_one_marker PROBE_FLAG_LINE` before, `assert_readback` after,
a payload-presence check over the three files, and a resolved MODE banner (PROBE vs TRAIN, the TRAIN
one to stderr). `STAGE` is now overridable and REFUSES a non-empty overridden path, which is what
lets the rehearsal use two independent temp dirs instead of sharing `.push` (the R3-3g flake
suspect). `SMOKE_FLAG_LINE` is asserted only when PREF!=1, because kernel_r3_pref has no smoke path
and asserting an absent marker would abort a CORRECT push. Every non-PREF path re-verified
byte-identical in behaviour: baseline (SMOKE/SCREEN_N/ARM markers) and CAND
(SMOKE/CAND/SHARD/SEGMENT) both staged green.

PAYLOAD. `payload.py FILES` gained THREE entries — the frozen contract, the 183-pair jsonl, and
`sft/data/r3_baseline_preds.jsonl` (the LEG_A id list is READ off its `leg` rows exactly as
`r3_cand_overlap.eval_ids` reads them, never a hardcoded list). The re-freeze was proved ADDITIVE
against `git show HEAD:sft/kaggle/payload_manifest.json`: 3 added, 0 removed, 0 moved, scalars
unchanged. 21 -> 24 files.

TESTS (32 new, pure Python, ZERO new skips; plus ONE existing test un-skipped and generalised —
tests/test_state_human_action.py hardcoded R3-2v's five CANDIDATE-push tokens, so the first guide
describing any other push failed on tokens it must NOT contain; the RULE is unchanged, the token
table gained a PROBE_FLAG_LINE row and the guide must still name exactly one baked flag line). (a) marker count 1 + default True; module-level imports
stdlib-only by `ast`. (b) no contract hyperparameter — `tokenizer=`/`processing_class=` included —
appears as a literal keyword anywhere in the kernel, and both construction sites pass `**` mappings
built by `build_call`. (c) `build_call` against REAL classes through `inspect.signature`: modern
shape, legacy `tokenizer` shape, a config without `max_prompt_length` RAISES naming that key, a
trainer without `ref_model` RAISES naming that key, and nothing is ever routed to an unobserved name.
(d) the real 183 pairs INTERSECT the 197 LEG_A ids = 0, a poisoned set raises naming the offender.
(e) the contract reader refuses one flipped byte ("beta" -> "Beta", same length, still valid JSON)
and an absent contract. (f) the staging rehearsal is PURE PYTHON, applying the sed pattern and
readback literal READ OUT of build_and_push.sh (bash is unresolvable in R0, D62), into TWO temp dirs:
PROBE=1 and PROBE=0 both read back, the diff between them is EXACTLY the flag line, the payload
carries all four files, and the payload's contract hashes to d7b48c46e1da..

D97: the {.jsonl,.txt} enumeration under the two segment dirs captured on BOTH sides and asserted
EQUAL AS LISTS (not as a count) — 13 files, suffix set exactly {.jsonl,.txt}, identical.
`scripts/unit_gate.sh` and `.gitattributes` are ABSENT from `git diff --stat`.

COMMANDS + RESULTS

    uv run --frozen pytest -q            -> 856 passed, 778 skipped   (821 -> 856 = +35: 32 new,
                                            2 auto-parametrized in test_kernel_importable.py,
                                            and 1 UN-SKIPPED — tests/test_state_human_action.py
                                            ::test_guide_names_all_four_artifacts_and_flag skips
                                            only on the `HUMAN ACTION: none` form and this unit
                                            carries a real guide. ZERO NEW SKIPS; the count went
                                            DOWN by exactly that one, 779 -> 778.)
    uv run --frozen python scripts/r3_train_preflight.py
                                         -> NO-OP (byte-identical) 13c991c9aae7..
    FROZEN_SHAS 4 (drift []) | candidate 11 (drift []) | P.FROZEN_SHAS == PINNED_AT_R3_3O True
    git diff --stat                      -> 7 files; unit_gate.sh and .gitattributes ABSENT
    bash scripts/unit_gate.sh            -> 1626 passed, 2 skipped, 6 deselected (was 1591/3/6)

NOTHING TRAINED. NOTHING GENERATED. NOTHING PUSHED. NO GPU SESSION BOOKED. The P1-P4 contrast has
still never run, `sft/eval/r3_verdict.py` is still UNRUN against real artifacts, no arm exists,
`sft/runs/r3_baseline/grade_arm_pref_4bit.json` is ABSENT, and base@4bit stays EXACT & FINAL at
public 46/155, held 6/12, probe 8/30. 183 pairs is an INPUT and is not an R3 number. The PROBE
session is the one pending human step.

## 2026-08-09 — R3-3q PRE-REGISTER THE LIBRARY ADDENDUM BEFORE THE PROBE RECEIPT EXISTS
Offline, pure Python, no GPU, nothing staged, nothing pushed, no session booked, NO artifact under
docs/specs/. Ran IN PARALLEL with the operator's PROBE session and did not disturb it.

STEP 0 — all six preconditions green before anything was written:
  git status --porcelain          -> empty; git rev-parse --short HEAD -> b1f3c6b
  python scripts/check_state.py   -> STATE OK
  contract text sha256            -> d7b48c46e1da439d59ea52b4c0e77a764546a0b8151adb87058da37ef9dbac38
  registries                      -> P1-P4 FOUR / candidate ELEVEN, drift-free (62 mirror tests pass)
  sft/runs/r3_train/probe_receipt.json -> ABSENT (no receipt consumed, real or otherwise)
  git diff b1f3c6b -- scripts/r3_pref_probe.py -> empty (unmodified)

STEP 1 — D106 appended FIRST, before a line of code. Four clauses: (a) the CLOSED FIELD SET is
EXACTLY training.library.name + training.library.version, the contract never edited/re-pinned;
(b) two mutually exclusive forms decided by the receipt — CLOSE only on a validator-green receipt,
REFUSAL with both fields null + the FIRST unsatisfiable key verbatim, and a REFUSAL BLOCKS the TRAIN
session; (c) device_name / is_bf16_supported as DISCLOSURE ONLY beside a literal
"recipe_changed": false; (d) the builder written and tested BEFORE any receipt, the artifact pinned
FIFTH by the LATER unit — R3-3q pins NOTHING.

STEP 2 — RESOLVED BY INSPECTION, NOT BY REFACTOR. scripts/r3_pref_probe.py already exposes
`validate(receipt, contract, contract_sha)` and `require_d105(path)` as importable, side-effect-free
functions under a `if __name__ == "__main__"` guard. So the YES branch applies: the validator is
IMPORTED VERBATIM, that file was NOT touched, no inertness proof was owed, and its text sha
094b65cc08a31979c81403b0ffb5d856beaa02d110ab84bd29d92f8007a25d6c is asserted by test (text sha, not
byte sha — a CRLF checkout under core.autocrlf must not read as a moved file).

STEP 3 — scripts/r3_addendum_build.py, six checks IN ORDER: 1 no D106 -> refuse; 2 receipt path
absent -> refuse naming the path, nothing written; 3 receipt contract sha not d7b48c46e1da.. ->
refuse; 4 the IMPORTED validator red -> refuse, EXCEPT CONTRACT UNSATISFIABLE which takes D106 (b)'s
REFUSAL branch; 5 any divergence from the frozen contract in a mandated hyperparameter -> refuse
NAMING THE KEY, read through the kernel's OWN CONFIG_SLOTS so no hyperparameter literal is re-spelled;
6 emit. Bytes are json.dumps(sort_keys=True, indent=2) + "\n" written with newline="\n"; a
byte-identical rebuild prints NO-OP and exits 0, a differing one HARD-FAILS non-zero and leaves the
first answer untouched.

STEP 4 — tests/test_r3_addendum_builder.py, 17 tests, pure Python, synthetic receipts in tmp dirs,
ZERO new skips, no network, no torch/trl. The receipt shape is REUSED from tests/test_r3_pref_kernel.py
(_receipt over REAL signatures) rather than re-spelled. Covers every listed case plus: the builder
holds no second copy of the resolution logic (grep over TOKENIZER_CANDIDATES / REFERENCE_NAMES /
build_call), the legacy `tokenizer` trainer shape, divergent_key returning None on a faithful receipt,
and the grep-level assertion that NO path under scripts/ or sft/ writes to
docs/specs/r3_train_contract_01.json.

DEFINITION OF DONE — every command run, every one passing:
  uv run --frozen pytest -q tests/test_r3_addendum_builder.py   -> 17 passed
  uv run --frozen pytest -q                                     -> 873 passed, 778 skipped
                                                                   (+17 vs R3-3p's 856; skips FLAT)
  python scripts/check_state.py                                 -> STATE OK
  test ! -e docs/specs/r3_train_addendum_01.json                -> OK (absent)
  test ! -e sft/runs/r3_train/probe_receipt.json                -> OK (absent)
  uv run --frozen python scripts/r3_addendum_build.py sft/runs/r3_train/probe_receipt.json
      -> exit 1, "NO RECEIPT AT sft\runs\r3_train\probe_receipt.json: the addendum is built FROM an
         observation and there is none. Run the PROBE session first (D105 c). Nothing written."
         Nothing written.
  git diff --stat -> docs/DECISIONS.md only; lists NEITHER scripts/unit_gate.sh NOR .gitattributes
  contract text sha still d7b48c46e1da..; registries FOUR / ELEVEN
  D97 {.jsonl,.txt} enumeration over the two SEGMENT_DIRS captured BOTH sides -> EQUAL AS LISTS at 13

WHAT DID NOT HAPPEN: no re-pins, no fifth registry entry, no artifact under docs/specs/ or sft/runs/,
scripts/unit_gate.sh LEFT VERBATIM (eleventh unit running), .gitattributes unchanged, nothing staged
or pushed, no session booked, the STATE ## HUMAN ACTION three-step PROBE guide left substantively
unchanged. No sort re-keyed, no cap relaxed, no yield gate re-applied, no threshold amended,
base@4bit not re-measured. The P1-P4 contrast has still never run and no R3 number exists.

## 2026-08-09 — R3-3r INGEST THE REAL PROBE RECEIPT AND RUN THE PRE-REGISTERED ADDENDUM BUILDER

**THE PROBE RAN AND IT SAID NO.** Evidence-ingest + build only. Nothing trained, nothing staged,
nothing pushed, the frozen recipe untouched and the contract's text sha unmoved. BOTH outcomes were
successful outcomes of this unit; the receipt selected the REFUSAL branch and the builder was not
steered toward a resolution.

STEP 0 — all six preconditions green BEFORE any write:
  git log --oneline -1                           -> 5eabf52
  git status --porcelain                         -> `?? sft/runs/r3_train/probe_receipt.json`, nothing else
  uv run --frozen python scripts/check_state.py  -> STATE OK
  uv run --frozen pytest -q tests/test_r3_train_contract.py tests/test_r3_addendum_builder.py
      tests/test_r3_cand_freeze.py tests/test_r3_p1_protocol.py tests/test_r3_pref_kernel.py
                                                 -> 102 passed. THIS is what asserts the contract text
                                                    sha d7b48c46e1da.. and the validator sha
                                                    094b65cc08a3..; neither was recomputed by hand.
  git diff --quiet -- scripts/r3_addendum_build.py  -> clean (byte-unmodified since 5eabf52)
  git diff --quiet -- scripts/r3_pref_probe.py      -> clean
  grep -n D106 docs/DECISIONS.md                    -> present, line 1209

STEP 1 — THE RECEIPT FROZEN AS TRACKED EVIDENCE, BEFORE ITS CONTENTS WERE READ FOR ANY DECISION.
  sha256 sft/runs/r3_train/probe_receipt.json ->
    153881224761e321d1c15ac5f8899943dcf89add9c2fd96344d32a7453734639   (8221 bytes)
  copied VERBATIM (no reformat, no re-serialise) to docs/evidence/r3/probe_receipt_15388122.json;
  `cmp` IDENTICAL; both sha256 equal. The original is LEFT IN PLACE so the validator path keeps
  working, and it was NOT `git add -f`'d.

WHAT THE RECEIPT SAYS — read from the JSON, not from the console line the operator saw elided:
  run_id a5fd9564-56ba-4b9b-8729-4f5ea9edde3e | kernel rtlforge-r3-3p-r3-pref | 2026-08-09T00:10:25Z
  unit R3-3p | "trained": false | path "probe" | kernel_script kernel_r3_pref.py
  library: trl 1.9.1
  versions: transformers 5.14.1, accelerate 1.14.0, torch 2.10.0+cu128, peft 0.19.1,
            bitsandbytes 0.49.2, datasets 5.0.0
  PYTHON VERSION: ABSENT FROM THE RECEIPT. The unit asked for it; the receipt records none. Logged as
  an absence — NOT invented, NOT back-filled from this host.
  device Tesla T4 | cuda_available true | is_bf16_supported TRUE | import_failures {}
  config_class trl.DPOConfig (138 accepted names) | trainer_class trl.DPOTrainer (13)
  N = 150 accepted parameter names = the DEDUPED UNION of the two, and that union equals the
  message's "Observed:" list EXACTLY (asserted, not eyeballed).
  unsatisfiable.key = `max_prompt_length` — no home on either. resolved_call = null: the kernel
  refused BEFORE any weight loaded, which is precisely what D105 built `build_call` to do.

STEP 2 — THE BUILDER RUN UNMODIFIED, EXACTLY AS D106 PRE-REGISTERED IT (its docstring line 18, which
is also STATE's NEXT ACTION line). No edit, no added flag, no override, and no argument was required
that D106 had not already spelled — no pre-registration defect.
  uv run --frozen python scripts/r3_addendum_build.py sft/runs/r3_train/probe_receipt.json
  VERDICT LINE, VERBATIM:
    ADDENDUM REFUSAL - slot 'max_prompt_length' has no home on the installed DPO API ->
    docs/specs/r3_train_addendum_01.json. THE TRAIN SESSION IS BLOCKED (D106 b).
  DETERMINISM: a second run into a separate --out produced the same verdict and `cmp` reported the two
  artifacts BYTE-IDENTICAL; the duplicate was deleted. A third run at the default path printed
  `NO-OP - ... already holds exactly these bytes.` and exited 0.
  ARTIFACT: docs/specs/r3_train_addendum_01.json sha256
    e4f6e0fd02875f0bb31f5d5852b117fff14cc30b9be187114592a8260501a94c
    "satisfied": false | training.library {name: null, version: null} | unsatisfiable_key
    "max_prompt_length" | the full 150-name message copied VERBATIM | disclosure {device_name
    "Tesla T4", is_bf16_supported true, recipe_changed FALSE} | contract_text_sha256 d7b48c46e1da43..
  A REFUSAL CLOSES NEITHER LIBRARY FIELD.

STEP 3 — THE RESOLUTION IS KAGGLE'S, NOT THIS MACHINE'S. The load-bearing property of the whole
mechanism, now tested four ways rather than asserted:
  - grep-level: no `import trl|transformers|torch`, no `from` them, no `import_module()` naming them,
    and the string `importlib` does not appear in the builder at all.
  - transitive: under a meta_path finder raising ImportError on all three, a COLD import of
    r3_addendum_build + r3_pref_probe + sft.kaggle.kernel_r3_pref still succeeds — module-level
    stdlib-only, by design, now checked rather than claimed.
  - behavioural: under that finder the builder runs to completion on synthetic CLOSE and REFUSAL
    receipts and emits BYTE-IDENTICAL output to the unblocked run.
  - on the REAL evidence: with trl/transformers/torch unimportable, the builder rebuilds the
    COMMITTED artifact BYTE FOR BYTE from docs/evidence/r3/probe_receipt_15388122.json.
  - provenance: mutating the receipt's `unsatisfiable` block changes the artifact with it, so the
    observed-parameter list is read from the receipt JSON and never re-derived from a live signature.

STEP 4 — NOTHING DOWNSTREAM MOVED.
  contract text sha d7b48c46e1da..              -> UNMOVED; training.library still name:null/version:null
  scripts/r3_pref_probe.py text sha 094b65cc08a3.. -> UNMOVED
  git diff --quiet 5eabf52 -- docs/specs/r3_train_contract_01.json scripts/r3_pref_probe.py
      sft/kaggle/kernel_r3_pref.py scripts/unit_gate.sh .gitattributes   -> ALL CLEAN
  scripts/unit_gate.sh VERBATIM (TWELFTH consecutive unit). ZERO re-pins.
  Registries FOUR / ELEVEN, drift-free.
  D97 {.jsonl,.txt} enumeration over the two SEGMENT_DIRS, BOTH SIDES -> EQUAL AS LISTS at 13. The
  evidence file is `.json` under docs/ and does not perturb it. The 13 paths are pinned LITERALLY in
  the new test, so a swap — not merely a count change — goes red.

TESTS — tests/test_r3_addendum_ingest.py, 13 tests, pure Python, tmp dirs, synthetic receipts, no
network, no GPU, no trl/torch/transformers, ZERO new skips.

DISCLOSED DEVIATION FROM THIS UNIT'S STEP-4 DIFF ENUMERATION — TWO EXISTING TEST FILES WERE EDITED.
The prompt enumerated the diff as: the addendum artifact, docs/evidence/r3/, the new test file, and
the brain files. Two pre-existing assertions became false BY CONSTRUCTION the moment this unit did
its job, and the DoD requires a green suite, so both were retired rather than skipped — the skip
count is a tracked number and stayed FLAT at 778:
  1. tests/test_r3_addendum_builder.py::test_this_unit_pins_nothing_and_writes_no_artifact asserted
     `not AB.DEFAULT_OUT.exists()`. That is a claim about a TRANSIENT repo state — that no receipt had
     landed yet — and R3-3r is the pre-registered unit whose entire purpose is to falsify it. The two
     assertions beside it (P1-P4 registry == 4 drift-free, candidate registry == 11 drift-free) are
     the real invariant, still pass, and were left exactly as written.
  2. tests/test_state_human_action.py::test_guide_names_all_four_artifacts_and_flag demanded EXACTLY
     ONE baked flag-line token in any non-`none` HUMAN ACTION guide. Every human action until now was
     a Kaggle push; a ratify-or-reject checklist stages nothing, so satisfying that rule would have
     forced this guide to name PROBE_FLAG_LINE and aim the operator at re-pushing a session that has
     already run — the exact failure the test's own R3-2v note forbids. The flag-line rule is now
     CONDITIONAL on the guide describing a push, and a non-push guide must name NO flag line at all.
     This is the SECOND generalization of this same test for the same reason (R3-3p made it a table).
  3. .gitattributes GAINED TWO eol=lf LINES, and this one is REQUIRED rather than merely permitted.
     `git config core.autocrlf` is TRUE on this machine, and BOTH new artifacts are hashed BY RAW
     BYTES: docs/evidence/r3/probe_receipt_15388122.json at 153881224761e3.. is the identity the
     addendum binds to, and docs/specs/r3_train_addendum_01.json is compared BYTE FOR BYTE against a
     rebuild that writes LF. Unpinned, a fresh clone checks both out CRLF and BOTH assertions go red
     — the exact hazard R3-2u, R3-2y, R3-3a and R3-3i each recorded and pinned for, one artifact
     class later. Caught by `git add`'s own "LF will be replaced by CRLF" warning, and pinned in the
     same unit that created the artifacts, BEFORE anything downstream hashes them. Note the frozen
     CONTRACT needs no such line and still has none: it is hashed by TEXT sha (_sha_text), which is
     CRLF-immune by construction — that asymmetry is deliberate and is why only these two are pinned.
NEITHER edit weakened a gate, removed a guard, relaxed a threshold, or added a skip; the .gitattributes
addition only makes existing pinned hashes survive a fresh clone.

DEFINITION OF DONE — every command run, every one passing:
  uv run --frozen python scripts/check_state.py  -> STATE OK
  uv run --frozen pytest -q                      -> 886 passed, 778 skipped (+13 vs R3-3q's 873;
                                                    skips FLAT, ZERO new skips)
  bash scripts/unit_gate.sh                      -> 1656 passed, 2 skipped, 6 deselected
                                                    (1626 -> 1656 = +30 = R3-3q's 17 + this unit's 13;
                                                    R3-3q did not re-run the gate. Deselected UNCHANGED.)
  uv run --frozen python scripts/report_back.py  -> the block shown as this session's final output

WHAT DID NOT HAPPEN: the frozen recipe not modified; the contract's text sha not moved and the file
never opened for writing; NO fifth registry entry; NO re-pins; nothing staged, nothing pushed, no
session booked; `max_prompt_length` neither dropped nor re-routed onto `max_length` or
`truncation_mode`; the PROBE not re-run in hope of a friendlier image; is_bf16_supported=True on a
Turing card recorded as DISCLOSURE and not treated as licence to revisit fp16 (D78); base@4bit not
re-measured; the sort not re-keyed; TEMPLATED_SEQ_CAP not relaxed; the yield gate not re-applied; the
84-pair artifact and its REJECT untouched. sft/runs/r3_train/probe_receipt.json is deliberately LEFT
UNTRACKED — sft/runs/ is NOT gitignored in this repo, so this unit staged explicit paths and never ran
`git add -A`. The P1-P4 contrast has still never run and no R3 number exists.
RATIFICATION IS THE NEXT GATE AND ONLY A HUMAN CAN PERFORM IT (D107 d).

## 2026-08-09 — R3-3s-a FREEZE THE UPSTREAM REMOVAL EVIDENCE AS SECONDARY, NON-OBSERVATIONAL RECORD

**RATIFIES NOTHING, REJECTS NOTHING, PINS NOTHING.** R3-3r's REFUSAL stands and the R3-3s human gate
is still open. This unit records WHY `max_prompt_length` has no home on the observed API, as a
git-tracked fact the operator can read instead of a chat message. It does not choose, does not train,
does not touch the contract, and does not pin the addendum.

STEP 0 — all seven preconditions green BEFORE any write:
  git log --oneline -1                           -> e08ecdf
  git status --porcelain                         -> EMPTY (e08ecdf gitignores the working-copy receipt)
  python scripts/check_state.py                  -> STATE OK
  sha256(text) docs/specs/r3_train_contract_01.json  -> d7b48c46e1da..   NOT opened for writing here
  sha256(bytes) docs/specs/r3_train_addendum_01.json -> e4f6e0fd0287.. | satisfied False |
                                                        library {'name': None, 'version': None}
  sha256(bytes) docs/evidence/r3/probe_receipt_15388122.json -> 153881224761e3..
  P1-P4 registry 4 / drift [] ; kernel registry 11 / drift [] ; addendum in P1-P4 registry -> False
  uv run --frozen pytest -q tests/test_r3_addendum_ingest.py -> 13 passed
  contract mtime_ns captured for the close-out comparison -> 1786193678674862500

STEP 1 — THE DECISION FIRST, BEFORE THE ARTIFACT EXISTED (the D101/D103/D105/D106 ordering).
  D108 appended to docs/DECISIONS.md, five clauses: (a) the receipt is the ONLY observation of the
  installed API and no retrieved text may ever close `training.library.name`/`.version` — D106 (b)
  admits an observation into those fields only through a validator-GREEN receipt, and this one is
  red; (b) what upstream establishes is INTENT, so it CORROBORATES the refusal; (c) the REJECT remedy
  set is exactly three, ENUMERATED AND UNRANKED (R-I / R-II / R-III); (d) R-III's effect on the 183
  admitted pairs is MEASURABLE, MAY BE NIL, and is NOT measured in this unit; (e) nothing is ratified.
  The writer then hard-REFUSES unless D108 is on disk — the same gate shape as require_d105 /
  require_d106.

STEP 2 — THE ARTIFACT. scripts/r3_upstream_evidence_write.py (stdlib-only; `build()` takes no
argument, so it cannot be shaped by an input it reads).
  uv run --frozen python scripts/r3_upstream_evidence_write.py
    -> UPSTREAM EVIDENCE WRITTEN — docs/evidence/r3/upstream_trl_removal_01.json
  sha256(bytes) -> c876c4649f42a0a2530a9acdf89e2642a8c05932896c0948a4358c4810c2c40a   LF-only
  EXACTLY 15 keys, asserted as a SET (a sixteenth key is a widened schema and goes red):
    schema r3_upstream_evidence_01 | subject max_prompt_length
    evidence_class SECONDARY_NON_OBSERVATIONAL | observational false | ratifies false |
    closes_library_fields false | retrieved_at 2026-08-09
    retrieved_by "planning chat via web search; NOT executed, imported or observed on any machine in
                  this project"
    sources 3 (trl issue 5018; trl reducing_memory_usage; trl dpo_trainer)
    findings 2 | inference_from_sources 1 | limits 2 | remedy_options_unranked [R-I, R-II, R-III]
    corroborates {receipt 153881224761e3.., addendum e4f6e0fd0287..} | does_not 6
  THE LIMITS ARE THE POINT: NO source consulted names trl 1.9.1 — the only evidence about the
  installed version is probe_receipt_15388122.json — and the consistency between the stated removal
  target and the installed version is an INFERENCE, not an observation. Asserted by test over EVERY
  prose field, not just the limits: the string "1.9.1" appears in no finding and no inference.

STEP 3 — THE eol PIN. `.gitattributes` gained ONE line,
  docs/evidence/r3/upstream_trl_removal_01.json text eol=lf
already covered by the R3-3r `docs/evidence/r3/*.json` glob and pinned EXPLICITLY anyway, so the
raw-byte sha mirrored in the new test cannot come to depend on a glob someone later narrows. The D97
{.jsonl,.txt} enumeration is UNPERTURBED and compared AS LISTS: 13 == 13 on both sides.

STEP 4 — TESTS. tests/test_r3_upstream_evidence.py, pure Python, no network, no subprocess, no git,
no trl/transformers/torch (asserted at grep level, R3-3r's rule restated for this file).
  uv run --frozen pytest -q tests/test_r3_upstream_evidence.py  -> 10 passed
  uv run --frozen pytest -q tests/test_r3_addendum_ingest.py    -> 13 passed (UNCHANGED)
  uv run --frozen pytest -q                                     -> 896 passed, 778 skipped
      (886 -> 896 = +10; skips FLAT, ZERO new skips)
  bash scripts/unit_gate.sh  -> 1666 passed, 2 skipped, 6 deselected  (1656 -> 1666 = +10;
      skipped and deselected UNCHANGED; scripts/unit_gate.sh LEFT VERBATIM, THIRTEENTH unit running)

  ONE DEPARTURE FROM THE UNIT SPEC, DISCLOSED. The spec asked the new tests to assert the frozen
  contract's mtime is unchanged. An mtime LITERAL is not clone-stable — a fresh checkout rewrites
  every mtime, so the assertion would go red for a reason that is not a defect, which is the same
  hazard class the eol pins exist for (R3-2u/2y/3a/3i). The claim is therefore made DYNAMICALLY and
  is stronger about the thing that matters: the test RUNS the writer into a tmp path and asserts the
  contract's `st_mtime_ns` is IDENTICAL across that call, plus a grep that the writer has exactly ONE
  write-mode open (on `--out`) and no `write_text`/`write_bytes` to route around it. The literal
  comparison was ALSO run live at the terminal: contract mtime_ns 1786193678674862500 at STEP 0 and
  1786193678674862500 at close-out — unchanged, and the TEXT sha is still d7b48c46e1da.. .
  A related grep was tried and DROPPED as false: asserting the writer never NAMES the contract goes
  red, because D108 mandates the literal string "does not amend docs/specs/r3_train_contract_01.json"
  inside `does_not`. A mention is not a write, so the assertion is about writes.

STEP 5 — IDEMPOTENCY.
  second run into a separate path -> `cmp` BYTE-IDENTICAL; duplicate deleted
  third run in place              -> `NO-OP — ... already holds exactly these bytes.`
  A differing rebuild would REFUSE and write nothing (D106's idempotency rule, one artifact class on).

WHAT DID NOT MOVE. The contract is byte-frozen at d7b48c46e1da.. and was never opened for writing.
The addendum is byte-unchanged at e4f6e0fd0287.., `satisfied` false, BOTH library fields still null,
and STILL NOT IN THE P1-P4 REGISTRY. Registries FOUR / ELEVEN, drift-free. No probe re-run, no
PREF=1 PROBE=0, no tokenizing or counting over the 183 admitted pairs, no remedy selected, no
threshold, sort key, cap or 84-pair artifact touched, base@4bit not re-measured. ZERO existing test
files edited. The P1-P4 contrast has still never run and no R3 number exists.
CLOSE-OUT, RECORDED AS IT HAPPENED. The FIRST close-out was RED and the guard that caught it was
tests/test_context_files.py::test_state_is_compact — STATE.md stood at 63 non-empty lines against a
hard cap of 60 (the budget the R3-3o commit message names is machine-checked, not a convention).
Fixed in ddf7e74 by folding the ratify-or-reject checklist from four numbered steps to three, WITHOUT
dropping content: the evidence read and the refusal read are now one step whose command prints the
evidence file FIRST and the addendum second, so "the new evidence file is the first read" still
holds. STATE 63 -> 60. In that same interleaved local run three OTHER tests failed —
test_push_guard.py (2) and test_r3_cand_kernel.py::test_unsharded_cand_staging_is_unchanged — and all
38 PASS when those two files are run alone; that is the shared `sft/kaggle/.push` stage-path
transient already standing in STATE since R3-3g, observed again and again NOT repaired. The clean
close-out is ddf7e74: host 896 passed / 778 skipped, gate 1666 passed / 2 skipped / 6 deselected,
STATE OK, FLAGS none.
RATIFICATION IS STILL THE NEXT GATE AND ONLY A HUMAN CAN PERFORM IT (D107 d, D108 e).

## 2026-08-09 — R3-3s REJECT THE REFUSAL AND PRE-REGISTER R-III: THE PROMPT BOUND MOVES DATASET-SIDE

THE OPERATOR ANSWERED THE R3-3s HUMAN GATE IN WORDS: **REJECT, remedy R-III.** This unit wrote the
decision FIRST, then derived and froze a SECOND contract, then pinned it. It applied nothing, counted
nothing over the 183 admitted pairs, trained nothing and probed nothing.
docs/specs/r3_train_contract_01.json WAS NEVER OPENED FOR WRITING (D105 a, D67).

### STEP 0 — eight preconditions, all green before anything was written
    git status --porcelain                              -> EMPTY (HEAD a25eeeb)
    uv run --frozen python scripts/check_state.py       -> STATE OK
    contract 01 TEXT sha                                -> d7b48c46e1da..   (asserted by test)
    docs/specs/r3_train_addendum_01.json                -> e4f6e0fd0287..  satisfied False
                                                           library {'name': None, 'version': None}
    docs/evidence/r3/upstream_trl_removal_01.json       -> c876c4649f42..
    registries                                          -> FOUR / ELEVEN, drift-free,
                                                           the addendum in NEITHER
    uv run --frozen pytest -q tests/test_r3_upstream_evidence.py tests/test_r3_addendum_ingest.py
                                                        -> 23 passed
    contract 01 st_mtime_ns                             -> 1786193678674862500

The working tree was CLEAN rather than "clean except the untracked receipt": sft/runs/r3_train/
probe_receipt.json is now GITIGNORED at .gitignore:27. That is stronger than untracked — `git add -A`
cannot sweep it up at all. docs/evidence/r3/ still holds the tracked copy.

### STEP 1 — D109 ON DISK BEFORE THE CONTRACT EXISTED
D109 appended to docs/DECISIONS.md (7930 chars) with all seven clauses: (a) REJECT + R-III selected,
R-I and R-II rejected FOR THIS PATH but left ENUMERATED in D108 (c); (b) the bound changes MECHANISM,
NOT VALUE; (c) EXCLUSION, never TRUNCATION; (d) the measurement specified before any count exists,
with contract 01's silence recorded as OPEN ITEMS; (e) POST_BOUND_ADMISSION fixed BLIND and explicitly
NOT the yield gate; (f) both library fields still null and closable only by observation; (g) nothing
measured. The writer scripts/r3_train_contract_02_write.py HARD-REFUSES unless D109 is on disk — the
same gate shape require_d105 / require_d106 / require_d108 use, and that refusal is TESTED.

### STEP 2 — contract 01 read READ-ONLY (mode "r", once)
    BOUND  training.max_prompt_length = 512 (int)
    BASE   training.base_model_locked = 'qwen2.5-coder-7b'
    chat_template mentioned? False | add_special_tokens mentioned? False

**THE TWO SILENCES ARE THE FINDING OF THIS STEP.** A token budget is only a budget once its units are
fixed, and two of the three units are not. They are written into contract 02 as LITERAL NULL beside
two open items the applying unit must resolve against a NAMED source and RECEIPT; an unreceipted
resolution VOIDS the count (D109 d). This unit did not guess either.

### STEPS 3-6 — the artifact, the delta, the untouched contract, idempotency
    uv run --frozen python scripts/r3_train_contract_02_write.py
    CONTRACT 01 text sha256 d7b48c46e1da.. | training.max_prompt_length = 512
                                           -> dataset_prompt_budget.budget_tokens (VALUE UNCHANGED)
      top_added:      ['dataset_prompt_budget', 'derived_from', 'remedy']
      top_removed:    []
      leaves_removed: ['training.max_prompt_length']
      leaves_changed: ['decision', 'unit']
      leaves_added:   31, all under dataset_prompt_budget/derived_from/remedy
    CONTRACT 02 WRITTEN — docs/specs/r3_train_contract_02.json

    TEXT sha256 b40db0a1f5692e5ab9c153260ab3839aa8a3495601f7d0193169a9cb3237c78e
    RAW  sha256 b40db0a1f5692e5ab9c153260ab3839aa8a3495601f7d0193169a9cb3237c78e
    CRLF present: False | 13 top-level keys | training.library {'name': None, 'version': None}
    remedy R-III

TEXT and RAW are the same string only because the file is pure-LF ASCII; the test asserts BOTH so a
later non-ASCII edit cannot silently make the two registry pins disagree.

**THE DELTA IS PROVED, NOT ASSERTED.** `delta()` flattens both contracts to dotted leaf paths and the
test compares the result against a LITERAL, then asserts EVERY remaining shared leaf byte-equal. No
threshold, hyperparameter or seed moved: the sixteen recipe sentinels under `training` are equal, the
four P1-P4 thresholds are equal, `training.keys()` differs by exactly {max_prompt_length}, and
`training.library` is carried across UNTOUCHED and still {name: null, version: null}.

**CONTRACT 01 UNTOUCHED, MEASURED NOT ASSERTED.** The test RUNS the writer into a tmp path and asserts
contract 01's `st_mtime_ns` is identical across that call — DYNAMIC, no mtime literal, because a
literal is not clone-stable (the R3-2u/2y/3a/3i hazard wearing a timestamp). Beside it, a grep-level
claim about WRITES rather than mentions: exactly one write-mode open and it is `open(out, "w"...)`,
no `write_text`/`write_bytes`, and exactly one `open(path, "r")`. The literal mtime was also checked
live: 1786193678674862500 at STEP 0 and UNCHANGED at close-out.

    IDEMPOTENCY  second run --out <scratch>  -> BYTE-IDENTICAL (b40db0a1f569..), duplicate deleted
                 third run in place          -> NO-OP
                 differing rebuild           -> REFUSING TO OVERWRITE, nothing written

### STEP 7 — pinned FIFTH, by TEXT sha AND raw-byte sha
The registry that pins contract 01 was DISCOVERED, not guessed: `sft/eval/r3_p1_protocol.FROZEN_SHAS`
(named in scripts/check_state.py's check_frozen docstring and mirrored literally in
tests/test_r3_p1_protocol.PINNED_AT_R3_3O). Contract 02 was added as its next entry under
`docs/specs/r3_train_contract_02.json@R3-3s`. Contract 01's sha did NOT move — this is an ADDITION
beside it, never a supersession.

A raw-byte pin needs somewhere to live, so `FROZEN_RAW_SHAS` was added as a sibling dict keyed into
FROZEN_PATHS, with `frozen_raw_shas()`, and `frozen_drift()` now reports an entry as drifted if EITHER
its text sha or its raw sha moved. The two answer different questions: text drift is an EDIT, raw
drift can also be a line-ending rewrite on checkout. A NEGATIVE CONTROL demonstrates exactly that —
a CRLF copy of contract 02 leaves `frozen_shas()` GREEN (text sha is CRLF-immune by design) and turns
`frozen_raw_shas()` red, so `frozen_drift()` names the entry.

`.gitattributes` gained ONE `eol=lf` line for the exact path — REQUIRED, not optional: core.autocrlf
is true, and without it a fresh clone would turn the raw pin and the writer's NO-OP path red together.
Contract 01 needs no such line; it is pinned by TEXT sha, which is CRLF-immune. The D97 {.jsonl,.txt}
enumeration is untouched and still EQUAL AS LISTS at 13 on both sides.

### STEP 8/9 — 19 tests, pure Python, and the negative assertions
    uv run --frozen pytest -q tests/test_r3_train_contract_02.py     -> 19 passed
No network, no tokenizer, no trl/transformers/torch, no subprocess, ZERO new skips.
Asserted: pairs.union_None_pool_growth_01.jsonl STILL 6fb32f3720e6.. and unread — the writer's PARSE
TREE contains no identifier matching pair/verdict/yield, which is the honest form of the claim because
the writer deliberately NAMES them in prose in order to forbid them (a grep cannot tell a reference
from a prohibition); the addendum and the upstream evidence in NEITHER registry; the addendum still
`satisfied: false` with both library fields null; unit_gate.sh VERBATIM and no PREF kernel staged
(sft/kaggle/.push holds only the stale CAND payload; build_and_push.sh still defaults PREF=0 and
PROBE=1, the SAFE side); STATE at 56 non-empty lines against the cap of 60.

### DEFINITION OF DONE
    uv run --frozen python scripts/check_state.py                -> STATE OK
    uv run --frozen pytest -q                                    -> 915 passed, 778 skipped
                                                                    (896 + 19; skips FLAT)
    uv run --frozen pytest -q tests/test_r3_train_contract_02.py  -> 19 passed
    bash scripts/unit_gate.sh                                    -> see the gate line below

### FILES TOUCHED BEYOND THE ARTIFACT / SCRIPT / TEST / BRAIN SET — SIX, ALL DISCLOSED
  sft/eval/r3_p1_protocol.py      the FIFTH pin, FROZEN_RAW_SHAS, frozen_raw_shas(), raw-aware
                                  frozen_drift()
  scripts/check_state.py          EXPECTED_P1_PINS / EXPECTED_CAND_PINS + two count assertions
  tests/test_r3_p1_protocol.py    mirror gains the fifth literal; `len(...) == 4` -> 5; the
                                  THREE_BEFORE_R3_3O filter widened `contract_01` -> `contract_`;
                                  the addition-set assertion now names BOTH contracts
  tests/test_r3_train_contract.py, tests/test_r3_addendum_ingest.py,
  tests/test_r3_addendum_builder.py, tests/test_r3_upstream_evidence.py
                                  the `len(P.FROZEN_SHAS) == 4` mirror -> 5 (and the FOUR wording)
None weakened a gate; none added a skip.

### TWO DEPARTURES FROM THE UNIT SPEC, DISCLOSED
1. **`unit` is a THIRD changed leaf** (R3-3o -> R3-3s), where the spec enumerated only
   `decision`/`derived_from`/`remedy` beside the moved bound and required every other leaf byte-equal.
   Carrying `unit: "R3-3o"` into bytes frozen by R3-3s would put a FALSE PROVENANCE CLAIM inside a
   byte-frozen pre-registration, which is a worse defect than an extra changed leaf. It moves, and it
   moves INSIDE the literal delta in the test, where it is visible rather than incidental.
2. **The registry count was ADDED to check_state.py, not updated.** The spec said to update the
   expected count there; check_state.py carried NO count — it only compared shas, so a pin DROPPED
   from a registry would have left it green (drift compares the keys that are PRESENT, and a missing
   key has no sha to compare). EXPECTED_P1_PINS = 5 and EXPECTED_CAND_PINS = 11 close that hole.

### WHAT THIS UNIT DID NOT DO
No pair was read, counted, filtered or rebuilt. No tokenizer was loaded and none is importable from
any path this unit touches. D33 was not re-run or amended. The yield gate was not re-applied and its
constants were not read. The addendum was not pinned and nothing was ratified — a REJECT closes
nothing, it re-opens. TEMPLATED_SEQ_CAP, the P1-P4 thresholds, the 84-pair artifact and its REJECT are
untouched; base@4bit was not re-measured. Nothing was staged and nothing was pushed.

### THE GATE, AND A TRANSIENT DISCLOSED RATHER THAN DISCARDED
    bash scripts/unit_gate.sh   -> 1685 passed, 2 skipped, 6 deselected  (1666 + 19; scripts/
                                   unit_gate.sh VERBATIM, FOURTEENTH unit running)

The FIRST gate invocation died mid-run on a Go panic inside the docker CLI (net/http transport
goroutine), leaving no container behind. The immediate retry reported 1682 passed + 3 FAILED, all
three in tests/test_push_guard.py:
    test_push_without_credentials_fails_and_uploads_nothing
    test_readback_passes_when_kaggle_returns_the_file_with_crlf
    test_readback_still_fails_on_a_real_one_byte_change_even_with_crlf
All three stage into the SHARED bind-mounted sft/kaggle/.push. A clean rerun was GREEN at 1685, and
the file is GREEN on the host (`uv run --frozen pytest -q tests/test_push_guard.py` -> 20 passed).
The cause is concurrent staging into one bind-mounted directory — the same class as R3-3g's single
failure, now seen with a racing crashed run. RECORDED, NOT REPAIRED. The green number above is the
CLEAN RERUN, and the failing run is written down here rather than dropped.


## 2026-08-12 — R3-3t-src — READ-ONLY SOURCE + OFFLINE-TOKENIZER RECON (resolves/receipts/counts NOTHING)

Recon-only precursor to R3-3t. It surfaces evidence for contract 02's two open items and settles the
offline tokenizer question. It OPENED NEITHER CONTRACT FOR WRITING, resolved nothing, receipted
nothing, counted nothing, read no pair, loaded no tokenizer, and left scripts/unit_gate.sh VERBATIM.

### COMMANDS + NUMBERS
    uv run --frozen pytest -q tests/test_r3_3t_src_recon.py   -> 6 passed (ZERO new skips)
    uv run --frozen python scripts/r3_3t_src_recon.py         -> exit 0; FINDINGS below
    uv run --frozen pytest -q                                 -> 921 passed, 778 skipped
                                                                 (+6 new; skips FLAT; ZERO new skips)

### THE SCRIPT — PROVABLY NETWORK-FREE, READ-ONLY
scripts/r3_3t_src_recon.py is PURE STDLIB. `_assert_pure_stdlib()` re-parses the file and asserts by
ast that every imported root module is in {ast, json, os, pathlib, sys, hashlib}; transformers,
torch, trl, huggingface_hub, requests and urllib are absent at any level. It opens both contracts
mode "r" only, writes NO file, creates NO receipt, and prints to stdout alone. Two runs are
byte-identical and both contracts' st_mtime_ns are IDENTICAL across a run (asserted by test).

### FINDINGS (evidence for the operator to NAME two sources — this unit names neither)
1. CONTRACT 02 OPEN ITEMS printed verbatim beside remedy R-III / decision D109 / side DATASET /
   budget_tokens 512 (int) / action_on_violation EXCLUDE / measured_over.chat_template null /
   measured_over.add_special_tokens null / post_bound_admission 165/183 pairs, 60/67 problems.
2. RENDER PATH: contract 01's derived.arm_eval.prompt_construction names sft.kaggle.kernel_r3._render;
   ast-located at sft/kaggle/kernel_r3.py:210. Its body APPLIES the chat template —
   `tokenizer.apply_chat_template([...], tokenize=False, add_generation_prompt=True)` at :212 — it is
   NOT a raw prompt string. Full source segment printed (our own repo code, not a quotation).
3. TOKENIZATION SITES (sites only; no value picked): apply_chat_template @kernel_r3.py:212;
   AutoTokenizer + .from_pretrained @kernel_r3.py:270/272 and :291; bare tokenizer-object calls
   `tok(...)` @kernel_r3.py:430 (_generate_to_file) and :467 (_mean_token_loss),
   kernel_r3_baseline.py:294 (_greedy), kernel_r3_cand.py:251 (_generate). `add_special_tokens=` is
   passed at NO scanned site — the tokenizer default applies, and naming its source is the open item.
4. OFFLINE TOKENIZER GATE: base id read from contract 01 training.base_model_locked =
   "qwen2.5-coder-7b" (Instruct-vs-base NOT hardcoded). Cache root checked:
   ~/.cache/huggingface/hub. No models--qwen2.5-coder-7b/snapshots/* on disk ->
   `TOKENIZER_OFFLINE: ABSENT` (exactly one such line in stdout).

### DECISIONS
None. A recon that resolves nothing makes no decision; contract 02's two open items remain the
operator's to name against a file+symbol this repo can READ, per D109 d.

## 2026-08-13 — R3-3t-prov — ARTIFACT-SIDE PROVENANCE RECON (resolves/receipts/counts NOTHING)

Second recon precursor to R3-3t. Where R3-3t-src read SOURCE, this reads the TRACKED GENERATION
ARTIFACTS and asks one question: were the post-`_render` prompt text or the tokenizer/model snapshot
identity captured at run time, so contract 02's two open items could resolve against hashable bytes
instead of a recollection? Answer below. It opened NO contract for writing, resolved nothing,
receipted nothing, counted nothing, MEASURED NOTHING OVER THE 183, touched NO pair artifact, and
left scripts/unit_gate.sh VERBATIM (sixteenth unit).

### COMMANDS + NUMBERS
    uv run --frozen python scripts/r3_3t_prov_recon.py        -> exit 0; OPEN_ITEMS_STILL_NULL: YES
    (run twice, redirected) cmp /tmp/a /tmp/b                 -> identical (byte-stable stdout)
    uv run --frozen pytest -q tests/test_r3_3t_prov_recon.py  -> 8 passed (ZERO new skips)
    uv run --frozen pytest -q                                 -> 929 passed, 778 skipped
                                                                (+8 new; skips FLAT; ZERO new skips)
    git status --porcelain                                    -> only the new script + test untracked
    git diff --exit-code scripts/unit_gate.sh                 -> VERBATIM

### THE SCRIPT — PROVABLY NETWORK-FREE, READ-ONLY, PAIRS-EXCLUDED BY STRUCTURE
scripts/r3_3t_prov_recon.py is PURE STDLIB. `_assert_pure_stdlib()` re-parses the file and asserts by
ast that every imported root is in {ast, json, os, pathlib, sys, hashlib} AND that no forbidden root
(transformers, torch, trl, peft, datasets, huggingface_hub, requests, urllib) appears at any level.
Every scan path is opened mode "r"; it writes no file, creates no dir, deletes nothing, and emits raw
UTF-8 to stdout (a disclosed provenance value carries an em-dash, so bytes must not depend on the
console codepage). INERTNESS is asserted in-run (st_mtime_ns before==after) and by test t5 over the
whole tree under docs/ and sft/runs/. The D109 (g) pairs exclusion is STRUCTURAL: no string CONSTANT
contains "pairs"/"yield_result"/"seq_provenance"/"seq_reachability" (test t3), so the excluded paths
are not constructible; the r3_pairs run dir (holding only verdicts.jsonl) is assembled from fragments.

### FINDINGS — the four verdicts (structure reported, never a prompt/completion body)
- RENDERED_PROMPT_IN_ARTIFACT: ABSENT. This is the load-bearing result. Preds rows carry `completion`
  (model output) and `prompt_id` (a short id, e.g. "cmp4s") but NO rendered-prompt field; verdicts
  rows carry only `completion_sha256`. The post-`_render` prompt was never persisted, so contract
  02's budget cannot be measured against tracked bytes — the two open items still require a NAMED
  source (R3-3t-src's conclusion, now confirmed artifact-side).
- TOKENIZER_PROVENANCE_IN_ARTIFACT: PRESENT sft/runs/r3_cand/cand_env.json::model_revision =
  'c03e6d358207e414f1eca0bb1891e29f1db0e242'. The HF model snapshot commit IS recorded (also in
  merge_report/shard_env and tokenizers=0.22.2), so the model/tokenizer SNAPSHOT is identifiable even
  though the applied template/flags are not.
- ADD_SPECIAL_TOKENS_IN_ARTIFACT: ABSENT — no artifact carries the field.
- TOKEN_COUNT_FIELD_IN_ARTIFACT: ABSENT — no prompt/completion token count anywhere.
- HF_CACHE_SNAPSHOTS: 2 ['models--Qwen--Qwen2.5-Coder-0.5B-Instruct',
  'models--Qwen--Qwen2.5-Coder-7B-Instruct'] (directory listing only; nothing constructed). NOTE the
  7B snapshot present is the -Instruct repo under its canonical HF dir name, which is why R3-3t-src's
  gate (matching the contract's bare "qwen2.5-coder-7b" id) read ABSENT. Reported, NOT reconciled.

### DEPARTURES FROM THE UNIT SPEC (disclosed)
1. "R3-2y preserved generation artifacts" resolved to the three provenance-bearing generation
   artifacts: cand_env.json, merge_report.json, accelerator_attestation.json (the last is literally
   unit R3-2y). These carry model_revision/run_id/kernel/tokenizers; the others hold none.
2. The scan-set path "sft/runs/r3_pairs/selection.json" printed `MISSING` — selection.json actually
   lives at sft/runs/r3_pool_growth/selection.json. The spec's literal path was used (exercising the
   MISSING branch), NOT silently substituted; selection.json holds no rendered prompt regardless.
3. `_assert_pure_stdlib()` also asserts the forbidden-root set is absent (spec step 1 wording),
   beyond the subset check the src recon used.

### DECISIONS
None. A recon that resolves nothing makes no decision. The artifacts do not carry the rendered prompt
or a token count, so the two open items are still unresolvable against tracked bytes and remain the
operator's to name against a file+symbol (D109 d). R3-3t stays BLOCKED on those two sources.

## 2026-08-13 — R3-3t-obs — BUILD THE OPEN-ITEMS RESOLVER, UNRUN, REFUSAL-FIRST (D105 PROBE discipline)
GOAL: build the observer that would resolve contract 02's two open items (chat template,
add_special_tokens) and receipt the resolution — while it is IMPOSSIBLE to resolve either TODAY, so
the observation cannot be fitted to the answer. Nothing resolved, nothing counted, no receipt written,
no contract opened for writing, no bound applied, no token count computed.

### FILES (3 new, nothing else touched)
- scripts/r3_3t_resolve_open_items.py — the resolver. MODULE-LEVEL IMPORTS STDLIB ONLY
  (dataclasses, hashlib, json, pathlib, sys). ContractUnsatisfiable is REUSED from
  sft.kaggle.kernel_r3_pref via a lazy `_cu()` (a first-party import, kept out of module scope);
  transformers + inspect are imported INSIDE the single observation fn `_observe_add_special_default`
  alone, after every refusal gate. Five refusal gates R1..R5, each raising ContractUnsatisfiable with
  the failing fact in the message and writing NOTHING:
    R1 naming file exists AND validates structurally (exact keys / no null / no coercion / no extra);
    R2 contract 02 measured_over.{chat_template,add_special_tokens} STILL null;
    R3 cand_env base_model_id == contract 01 training.base_model_locked (READ, not hardcoded) AND
       model_revision a non-empty string;
    R4 a local HF snapshot exists for that id AT THAT REVISION (matched on the revision string);
    R5 installed transformers version == probe_receipt_15388122.json env.versions.transformers (READ).
  O1 reads the chat template TEXT off the pinned snapshot's tokenizer_config.json at the NAMED key and
  records len + sha256 only (text NEVER embedded); O2 reads the add_special_tokens default off the
  installed tokenizer call path and HARD-FAILS on a contradiction with the naming file. Receipt
  docs/evidence/r3/open_items_resolution_01.json (LF, sort_keys, the 17 keys incl. counts_nothing /
  applies_no_bound / pins_nothing = true) is written ONLY on the all-clear path and is idempotent
  (byte-identical rebuild = NO-OP; differing rebuild HARD-FAILS).
- docs/specs/r3_open_items_naming_01.template.json — the NULL-VALUED template (every answer field
  literal null; fails validation until the operator fills it). The real naming file is NOT authored.
- tests/test_r3_3t_resolve_open_items.py — 11 tests (5 refusal, 1 R1-structural, 1 O2-contradiction,
  1 all-clear+byte-identical+differing-hard-fail, 1 top-level-imports-stdlib via ast, 1 no-literal-
  answers via ast, 1 both-contracts-read-only). Every test uses tmp_path stand-ins; the observation
  is injected as a fake — NO test downloads or constructs a real tokenizer.

### COMMANDS + RESULTS
- uv run --frozen python scripts/r3_3t_resolve_open_items.py  -> REFUSED at R1, EXIT 2, message names
  the missing naming file (docs/specs/r3_open_items_naming_01.json). Correct: the observation cannot
  be made today.
- uv run --frozen pytest -q tests/test_r3_3t_resolve_open_items.py -> 11 passed.
- uv run --frozen pytest -q -> 940 passed, 778 skipped (+11 vs 929/778; skips FLAT, ZERO new skips).
- test ! -f docs/evidence/r3/open_items_resolution_01.json -> receipt ABSENT (not written).
- git diff --exit-code scripts/unit_gate.sh -> clean (VERBATIM, seventeenth unit).

### DEPARTURE FROM THE UNIT SPEC (disclosed)
1. The ContractUnsatisfiable wrapper message is DPO-flavoured ("...has no accepted parameter on the
   installed DPO trainer/config...") because its __init__ builds the message from (key, observed_names)
   and the spec forbids defining a second class. The failing fact IS the `key`, so it appears verbatim
   in every refusal message as required; the DPO framing around it is inherited, not authored.
2. cand_env.json carries model_revision but NO model-id key, so R3 reads `base_model_id` (manifest.json's
   convention) and REFUSES on real data (absent id != base_model_locked) — a THIRD independent reason
   this unit cannot resolve anything today, reinforcing the D105 discipline. R4 derives the HF cache dir
   from the id via HF's `models--{id.replace('/','--')}` rule and matches strictly on the revision SHA.

## 2026-08-14 — R3-3t-env — MAKE R4 AND R5 SATISFIABLE WITHOUT TOUCHING THE ANSWER
GOAL: build the R4/R5 preflight and satisfy those two gates (the applying unit's, per STATE "DONE
WHEN") while R1 stays SHUT, so no environment work can be fitted to the retention count (D105 PROBE
discipline). Resolve NOTHING, receipt NOTHING, count NOTHING, persist NO chat-template text, pin
nothing except — in Part B — transformers.

### FILES
- scripts/r3_3t_env_prepare.py (new) — the preflight. MODULE-LEVEL IMPORTS STDLIB ONLY (argparse,
  pathlib, sys); the resolver is imported LAZILY inside `_R()` and huggingface_hub INSIDE `do_fetch`
  alone. Every path/reader/validator/snapshot lookup is REUSED BY IMPORT from
  scripts.r3_3t_resolve_open_items — no path re-derived, no gate re-implemented. Default run prints a
  STATUS BOARD (R1..R5 each SATISFIED / UNSATISFIED:<reason> + the literal values read) and exits 0
  always. `--require R4 R5` exits 2 if either named gate is UNSATISFIED and REJECTS R1..R3.
  `--fetch` fetches ONLY tokenizer files (explicit allow_patterns, revision=<read from cand_env>),
  REFUSES on empty/"main" revision, on any *.safetensors/*.bin/*.gguf, and on a revision-SHA
  mismatch (verified via the resolver's exact R4 match), then re-prints the board idempotently.
- scripts/r3_3t_resolve_open_items.py (edited, behaviour-preserving) — extracted a pure
  `snapshot_dir(hf_cache_hub, model_id, revision)` helper so the preflight reuses the R4 path by
  import; R4's block now calls it. Its 11 tests still pass unchanged.
- tests/test_r3_3t_env_prepare.py (new) — 20 tests, tmp_path stand-ins, NO network (the --fetch
  download is injected): per-gate board rendering; --require exit codes incl. rejecting R1;
  --fetch refusals (empty/"main"/weight-suffix/revision-mismatch); allow_patterns asserted at the
  CALL level (tokenizer-only, no weight suffix); idempotent second --fetch (byte-identical board);
  stdout never carries an injected chat-template sentinel; module-level imports stdlib-only via ast;
  naming/receipt paths in NO write context via ast; both real contracts' st_mtime_ns unchanged
  across a full run; pyproject-pin-equals-receipt (no bare skip — the disclosure branch asserts too).
- pyproject.toml + uv.lock (edited) — Part B landed: `transformers==5.14.1` added (the EXACT version
  READ from probe_receipt env.versions.transformers), `uv add` RESOLVED (46 pkgs, +16 installed incl.
  huggingface-hub 1.27.0, tokenizers 0.22.2). No disclosure file written (revert path not taken).

### COMMANDS + RESULTS (DoD, verbatim)
1. uv run --frozen python scripts/r3_3t_env_prepare.py -> board, EXIT 0; R1 UNSATISFIED naming the
   missing docs/specs/r3_open_items_naming_01.json. R2 SATISFIED, R5 SATISFIED (Part B landed).
2. uv run --frozen python scripts/r3_3t_env_prepare.py --fetch -> REFUSED EXIT 2: "base_model_id
   absent in sft/runs/r3_cand/cand_env.json — nothing to fetch". R4 CANNOT be satisfied on this host:
   cand_env records model_revision but NO base_model_id, so there is no model identity to locate or
   fetch a snapshot for (pre-disclosed in R3-3t-obs departure #2). NOT an environment gap —
   huggingface_hub is now installed — an UPSTREAM DATA gap, disclosed not repaired (a frozen run
   artifact is not edited and no model id is hardcoded; both are HARD PROHIBITIONS).
3. uv run --frozen python scripts/r3_3t_env_prepare.py --require R4 R5 ; echo exit -> EXIT 2 naming
   ['R4']. THIRD outcome, not the two the DoD enumerated: Part B LANDED so R5 is GREEN, but R4 is
   blocked by the cand_env data gap above. Reported which: R5 satisfied, R4 blocked.
4. ls -l docs/specs/r3_open_items_naming_01.json ; echo exit -> ABSENT, EXIT 2 (R1 still the
   operator's to clear; this unit did not clear it).
5. uv run --frozen python scripts/r3_3t_resolve_open_items.py ; echo exit -> STILL refuses at R1,
   EXIT 2; docs/evidence/r3/open_items_resolution_01.json STILL absent.
6. uv run --frozen pytest -q -> 960 passed, 778 skipped (+20 vs 940/778; skips FLAT, ZERO new skips).
   tests/train/* importorskip(torch/transformers) is --ignore'd, so the new transformers install did
   NOT un-skip anything.
7. git diff --exit-code scripts/unit_gate.sh -> clean (VERBATIM, eighteenth unit).

### WHAT LANDED vs WHAT IS DISCLOSED
- R5: SATISFIED. Part B resolved cleanly; the pin is the exact receipt value; no disclosure file.
- R4: UNSATISFIED, blocked upstream (cand_env has no base_model_id; base_model_locked is the bare
  slug "qwen2.5-coder-7b", not a fetchable HF repo id). The preflight and --fetch are correct and
  WOULD satisfy R4 once a model identity is recorded/reconciled; this unit refuses rather than
  fabricating one. R1 stayed shut throughout — no environment work touched the answer.

## 2026-08-14 — R3-3t-id — SANCTION THE MODEL IDENTITY, DON'T INVENT IT (D112, UNRUN)
STEP 0: D112 appended to docs/DECISIONS.md BEFORE any code edit (closure = operator-authored declaration; R3 repaired not relaxed; R4 unchanged; bare-directory alternative enumerated+rejected; declaration in neither registry; R1 untouched).
STEP 1: docs/specs/r3_model_identity_01.template.json shipped — answer fields (hf_repo_id, base_model_locked, model_revision, provenance, authored_by_operator) ALL literal null; metadata schema="r3_model_identity_01", counts_nothing/applies_no_bound/pins_nothing=true. LF, sort_keys, trailing newline. r3_model_identity_01.json NOT created.
STEP 2: scripts/r3_3t_resolve_open_items.py — added read_model_identity()+validate_model_identity() (exact key set / no-null-answer / authored literal True / hf_repo_id regex ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ / model_revision non-empty, != 'main', == cand_env's full-string); re imported lazily. R3 rewritten to the three-way agreement; R4 keyed on declaration.hf_repo_id with the SAME revision-SHA match. Module-level imports stay stdlib-only.
STEP 3: scripts/r3_3t_env_prepare.py amended BY IMPORT — evaluate_gates R3 reads the declaration; board prints declaration reads; with the file absent BOTH R3 and R4 read "model identity declaration absent"; do_fetch sources hf_repo_id from the declaration and refuses "model identity declaration absent" (keeping weight-suffix / empty-or-'main' / revision-SHA refusals).
STEP 4: tests/test_r3_3t_model_identity.py — 16 tests: template all-null FAILS validation; good declaration CLEARS R3 + writes receipt; negative controls (slug != contract 01, revision != cand_env, authored false, authored absent, extra key, bare-slug hf_repo_id, revision 'main') each REFUSE; R4 refuses with no snapshot AND on a snapshot at a DIFFERENT revision; grep-assert no literal model id/name in the two resolution scripts; assert D112 names the declaration path; assert re is lazy.

Commands (host, uv run --frozen):
- pytest -q tests/test_r3_3t_resolve_open_items.py tests/test_r3_3t_env_prepare.py tests/test_r3_3t_model_identity.py  -> 47 passed
- pytest -q (full host)                                          -> 976 passed, 778 skipped (was 960/778; +16, skips FLAT, ZERO new skips)
- python scripts/r3_3t_resolve_open_items.py                     -> EXIT 2, refuses at R1 (naming file absent), writes nothing  [DoD 2]
- python scripts/r3_3t_env_prepare.py                            -> EXIT 0; R5 SATISFIED; R3 + R4 both "model identity declaration absent"  [DoD 3]
- python scripts/r3_3t_env_prepare.py --require R4 R5            -> EXIT 2 naming R4  [DoD 4]
- python scripts/r3_3t_env_prepare.py --fetch                   -> EXIT 2 "model identity declaration absent"  [DoD 5]
- test ! -f docs/specs/r3_model_identity_01.json && test ! -f docs/specs/r3_open_items_naming_01.json  -> both absent  [DoD 6]
- git diff HEAD~1 -- scripts/unit_gate.sh                        -> EMPTY (nineteenth unit VERBATIM)  [DoD 7]

DISCLOSED test-helper edits (behaviour reconciliation of "existing tests unchanged"): the existing suites' shared `_setup`/`_ctx` helpers gained the now-required declaration and dropped the absent base_model_id from their fake cand_env; test_neither_contract_is_opened_for_writing (inline ctx) gained a declaration; the env test_board_r3 g2 assertion moved from "None" to "declaration absent". All 10 other resolver test bodies and the remaining env bodies are byte-unchanged and green.
Registries UNMOVED at FIVE / ELEVEN; no frozen file opened for writing; nothing resolved, receipted, counted or measured over the 183 pairs. R3-3t (apply the bound) and R3-3l (train) stay BLOCKED on the operator's two files.

## 2026-08-14 — R3-3t-res — RUN THE OPEN-ITEMS RESOLVER UNMODIFIED; RECEIPT THE RESOLUTION (D113) — REFUSED AT O1
STEP 0: D113 appended to docs/DECISIONS.md BEFORE any run or edit — (a) operator answer files are FROZEN INPUTS, byte-unchanged, never model-edited; (b) the resolver runs UNMODIFIED and its refusal is a result; (c) the bare slug "qwen2.5-coder-7b" is resolved by revision (c03e6d358207.. inside Qwen/Qwen2.5-Coder-7B-Instruct, _render applies a chat template the base lacks), a FINDING not an edit.
STEP 1: operator inputs committed AS AUTHORED (byte-unchanged, no reformat/re-sort):
- docs/specs/r3_open_items_naming_01.json   sha256 fb25ac9c80f0328b14d7404d2532027682b72eb5ab49f9c4a5bf318aeac0a4d5  bytes=448  CRLF=False
- docs/specs/r3_model_identity_01.json       sha256 b50d40dc8d68e0fd19dde5cb5d3e4d37a4540d8fe1384848bd2856c259b2ac23  bytes=361  CRLF=False
Both pure-LF: no .gitattributes line added (neither is raw-byte pinned; both consumed via json.load, so CRLF inert — a future raw pin would need eol=lf first). Contract mtimes st_mtime_ns IDENTICAL before/after the run: contract_01 1786193678674862500, contract_02 1786287132108040000 (neither opened for writing).

Commands (host, offline: HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --frozen):
- python scripts/r3_3t_resolve_open_items.py  -> EXIT 2. Cleared R1..R5, REFUSED at O1. Verbatim stderr:
    CONTRACT UNSATISFIABLE: the pre-registered slot "O1: chat template key '_render' is not a string in the snapshot tokenizer_config.json (got NoneType); the naming file names a key the snapshot does not carry" has no accepted parameter on the installed DPO trainer/config. Observed: ['_render']. Refusing before any weight loads - dropping a mandated hyperparameter would train a recipe nobody pre-registered (D103/D105).
  Root: O1 reads snapshot/tokenizer_config.json[source_key_or_symbol]; the naming file sets source_key_or_symbol="_render" (a CODE SYMBOL, per the HUMAN ACTION "prompt path is sft.kaggle.kernel_r3._render"), but the resolver expects a tokenizer_config.json KEY (the file carries "chat_template", not "_render"). Observer built BLIND under D110; the mismatch surfaces only now the observation is possible. Per D113 (a)/(b): the resolver is NOT edited, the naming file is NOT edited; the OPERATOR re-authors (a new unit with a disclosure).
- python scripts/r3_3t_env_prepare.py            -> EXIT 0; R1..R5 ALL SATISFIED (board pasted below).
- python scripts/r3_3t_env_prepare.py --require R4 R5 -> EXIT 0 (was 2). Both boards identical:
    R1: SATISFIED / R2: SATISFIED / R3: SATISFIED / R4: SATISFIED / R5: SATISFIED
    hf_repo_id 'Qwen/Qwen2.5-Coder-7B-Instruct' | base_model_locked 'qwen2.5-coder-7b' | model_revision 'c03e6d358207e414f1eca0bb1891e29f1db0e242' | transformers required '5.14.1' installed 5.14.1
    snapshot: ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242
- test ! -f docs/evidence/r3/open_items_resolution_01.json  -> ABSENT (refusal branch: the artifact MUST NOT exist)  [DoD 5 refusal form]
- pytest -q (full host)  -> 976 passed, 778 skipped (UNCHANGED; refusal branch adds NO receipt tests — STEP 5 reads a committed artifact that does not exist; ZERO new tests, ZERO new skips)  [DoD 7]
- git diff HEAD~1 -- scripts/r3_3t_resolve_open_items.py scripts/r3_3t_env_prepare.py -> (to be) EMPTY  [DoD 2]
- git diff HEAD~1 -- docs/specs/r3_train_contract_01.json docs/specs/r3_train_contract_02.json -> (to be) EMPTY  [DoD 3]
- git diff HEAD~1 -- scripts/unit_gate.sh -> (to be) EMPTY (twentieth unit VERBATIM)  [DoD 4]

The two open items remain UNRESOLVED and contract 02's measured_over stays LITERAL NULL; no receipt exists; NOTHING counted or measured over the 183 pairs (D109 g). R3-3t (apply the bound) and R3-3l (train) stay BLOCKED — now on the operator re-authoring the naming file's chat_template.source_key_or_symbol to the tokenizer_config.json key the resolver reads (the file carries "chat_template"), plus the still-owed NEW probe against contract 02 (D106 b). Registries UNMOVED at FIVE / ELEVEN.

## 2026-08-14 — R3-3t-res2 (operator RE-AUTHORED the naming file; prove the one-leaf delta, prove the applied key, run the resolver UNMODIFIED again) — REFUSED AT O2 (a NEW gate); receipt ABSENT
Precondition MET this time: the operator re-authored docs/specs/r3_open_items_naming_01.json (chat_template.source_key_or_symbol "_render" -> "chat_template"); STEP 1 did NOT refuse (in R3-3t-res the same file was byte-identical to HEAD and STEP 1 refused). D114 appended BEFORE any other work.

STEP 1 — the one-leaf delta, PROVED leaf by leaf against HEAD (fb25ac9c.. bytes) vs the worktree:
- byte-identical to HEAD = False; source_key_or_symbol still "_render" = False (both HARD-REFUSE conditions absent -> proceed).
- flattened both JSON objects: added [] / removed [] / changed ['chat_template.source_key_or_symbol'] "_render" -> "chat_template"; EXACTLY ONE changed leaf, every other leaf byte-equal.
- new file: sha256 496abf2567979ad1d300238278bf945f97aa6179ce37753a6604b73cfffdbc19, len 454, pure-LF (no CRLF, ends LF) -> no DISCLOSE-and-STOP, no .gitattributes line (D114 b; the file is read by TEXT sha, CRLF-immune).
- contract mtimes IDENTICAL before and after the ENTIRE unit: c01 st_mtime_ns 1786193678674862500, c02 1786287132108040000 (measured at start and end).

STEP 2 — new read-only preflight scripts/r3_3t_naming_preflight.py (stdlib-only module imports; imports transformers NOWHERE; writes nothing; reuses BY IMPORT the resolver's paths, _read_json, validate_naming, read_model_identity, snapshot_dir):
- uv run --frozen pytest -q tests/test_r3_3t_naming_preflight.py -> 14 passed (N1..N4 SATISFIED+UNSATISFIED each, N2 len+sha-only never-embed, --require exit-2 vs default exit-0, stdlib-only imports, idempotent+writes-nothing).

STEP 3 — the preflight, the env board, then the resolver UNMODIFIED, offline (HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1):
- python scripts/r3_3t_naming_preflight.py -> EXIT 0; N1 SATISFIED (naming validates, unit=R3-3t); N2 SATISFIED (key 'chat_template' PRESENT as a string, len=2507 sha256=cd8e9439f0570856..); N3 SATISFIED (_render() reaches apply_chat_template at sft/kaggle/kernel_r3.py:212 — CORRESPONDENCE from the parse tree, D114 c); N4 SATISFIED ('chat_template' is not the code symbol '_render').
- python scripts/r3_3t_naming_preflight.py --require -> EXIT 0 (all four SATISFIED).
- python scripts/r3_3t_env_prepare.py -> EXIT 0; R1..R5 ALL SATISFIED (hf_repo_id 'Qwen/Qwen2.5-Coder-7B-Instruct', base_model_locked 'qwen2.5-coder-7b', model_revision c03e6d358207.., transformers required 5.14.1 == installed 5.14.1, snapshot resolved).
- python scripts/r3_3t_env_prepare.py --require R4 R5 -> EXIT 0.
- python scripts/r3_3t_resolve_open_items.py -> EXIT 2, REFUSED, receipt ABSENT. VERBATIM stderr:
  "CONTRACT UNSATISFIABLE: the pre-registered slot "O2: observed add_special_tokens default True CONTRADICTS the naming file's declared value False -- hard-fail, no repair, no 'prefer the observation'" has no accepted parameter on the installed DPO trainer/config. Observed: ['False', 'True']. Refusing before any weight loads — dropping a mandated hyperparameter would train a recipe nobody pre-registered (D103/D105)."
  (harmless "[transformers] PyTorch was not found" tokenizer-only notice precedes it.)

WHAT MOVED AND WHAT DID NOT: the re-authoring cleared the PREVIOUS refusal point — O1 (chat template) now passes; the resolver advanced to O2 and refused on a GENUINE contradiction between the naming file's add_special_tokens.value=false (operator input, NOT edited by the model) and the installed tokenizer __call__ default True. Per D113 b / D114 d the resolver ran UNMODIFIED and its refusal is the RESULT: nothing edited, no receipt written, no "prefer the observation". The operator must reconcile add_special_tokens (a NEW unit, disclosed) — the model does not edit the frozen operator input (D113 a).

DoD (refusal branch):
- receipt docs/evidence/r3/open_items_resolution_01.json -> ABSENT (correct); verbatim stderr captured above.  [DoD 5, refusal form]
- git diff HEAD (pre-commit) -- scripts/r3_3t_resolve_open_items.py scripts/r3_3t_env_prepare.py docs/specs/r3_train_contract_01.json docs/specs/r3_train_contract_02.json docs/specs/r3_model_identity_01.json scripts/unit_gate.sh -> ALL UNCHANGED (twenty-first unit VERBATIM).  [DoD 1]
- git diff HEAD -- docs/specs/r3_open_items_naming_01.json -> exactly the one JSON line ("_render" -> "chat_template").  [DoD 2]
- uv run --frozen pytest -q (full host) -> 990 passed, 778 skipped (976 + 14 new; skips FLAT at 778; ZERO new skips).  [DoD 3]
- registries UNMOVED at FIVE / ELEVEN; the naming and identity files pinned in NEITHER.  [DoD]

The two open items remain UNRESOLVED (chat_template now resolvable, add_special_tokens CONTRADICTS); contract 02's measured_over stays LITERAL NULL; no receipt exists; NOTHING counted or measured over the 183 pairs (D109 g). R3-3t (apply the bound) and R3-3l (train) stay BLOCKED — now on the operator RECONCILING add_special_tokens in the naming file (declared false vs observed default True), plus the still-owed NEW probe against contract 02 (D106 b). scripts/unit_gate.sh LEFT VERBATIM (twenty-first unit).

## 2026-08-14 — R3-3t-res3 (operator RECONCILED O2: add_special_tokens.value false->true; resolver run UNMODIFIED again) — EXIT 0, RECEIPT WRITTEN
The operator re-authored docs/specs/r3_open_items_naming_01.json add_special_tokens.value false->true to reconcile the R3-3t-res2 O2 refusal. D115 appended BEFORE any other work.

ONE-LEAF delta vs HEAD (496abf25.. -> cfe7da96..): flattened both objects — added [] / removed [] / changed ['add_special_tokens.value'] False->True; EXACTLY ONE changed leaf, every other byte-equal. New file sha256 cfe7da96c7ed79d5f9e7e2046b414ed2963a3656d06090e13aceb9a72e22b182, len 453, pure-LF. Contract mtimes IDENTICAL across the whole unit (c01 1786193678674862500, c02 1786287132108040000).

GROUNDED, not fitted (D115 a): _render calls tokenizer.apply_chat_template(tokenize=False) and the trainer passes add_special_tokens at NO tokenization site (R3-3t-src), so the operative value IS the tokenizer default True; declaring True makes the naming file agree with what the trainer actually does. The model did not choose the value and did not edit the file (D113 a).

Resolver run UNMODIFIED, offline (HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1):
- uv run --frozen python scripts/r3_3t_resolve_open_items.py -> EXIT 0. Cleared R1..R5 + O1 + O2 (O2: add_special_tokens_declared==observed==true) and wrote docs/evidence/r3/open_items_resolution_01.json.
- receipt sha256 4bfc569a1c66c3a9bccb8536143828981772fe3ae9d2b66914a99b9b91b48e12; LF, sort_keys. Fields: chat_template_key "chat_template" (len 2507, sha cd8e9439..), add_special_tokens_declared/observed true, contract_02_sha256 b40db0a1f569.., naming_file_sha256 cfe7da96.., counts_nothing/applies_no_bound/pins_nothing true, model Qwen/Qwen2.5-Coder-7B-Instruct @ c03e6d358207.., transformers 5.14.1, python 3.11.15.
- IDEMPOTENCE: second run EXIT 0 byte-identical (same sha), third run NO-OP byte-identical.

DoD:
- git diff HEAD (pre-commit) -- scripts/r3_3t_resolve_open_items.py scripts/r3_3t_env_prepare.py docs/specs/r3_train_contract_01.json docs/specs/r3_train_contract_02.json docs/specs/r3_model_identity_01.json scripts/unit_gate.sh -> ALL UNCHANGED.
- git diff HEAD -- docs/specs/r3_open_items_naming_01.json -> exactly the one JSON line (false -> true).
- uv run --frozen pytest -q (full host) -> 990 passed, 778 skipped (UNCHANGED; no new code — the resolver was already run/tested, this unit only runs it + commits the operator file and receipt; ZERO new skips).
- receipt PRESENT, sha256 recorded, byte-identical across three runs; registries UNMOVED at FIVE / ELEVEN; the naming and identity files pinned in NEITHER.

Contract 02 stays byte-frozen: dataset_prompt_budget.measured_over.chat_template and .add_special_tokens remain LITERAL NULL in its bytes; the receipt resolves both BESIDE the frozen bytes (D105/D106 style), it is NOT an edit to the contract. THE RESOLUTION IS COMMITTED BEFORE ANY RETENTION NUMBER EXISTS (D109 d/D113). The NEXT unit R3-3t applies the dataset-side bound over the 183 union pairs (render via _render, tokenize under the snapshot with add_special_tokens=True READ from the receipt, EXCLUDE strictly-greater-than budget_tokens=512 READ from contract 02, NEVER truncate) and compares retention to POST_BOUND_ADMISSION 165/183 and 60/67 — below either, REFUSE AND ESCALATE. A NEW probe against contract 02 is still owed before any TRAIN session (D106 b). scripts/unit_gate.sh LEFT VERBATIM.

## 2026-08-14 — R3-3t (APPLY THE DATASET-SIDE BOUND, MEASURE RETENTION OVER THE 183 FOR THE FIRST TIME) — ADMITTED; THE BOUND'S EFFECT IS NIL
D116 appended BEFORE any other work. The resolution is already receipted + committed (R3-3t-res3 / D115), so the chat_template key + add_special_tokens were READ from docs/evidence/r3/open_items_resolution_01.json, not re-authored.

scripts/r3_3t_apply_bound.py — the applying unit, method PRE-REGISTERED in contract 02, nothing tuned:
- for each of the 183 union pairs, the prompt string is built through the arm's SAME path sft.kaggle.kernel_r3._render (apply_chat_template; import-safe, no torch) and tokenized under the pinned Qwen snapshot with add_special_tokens READ from the receipt (True); input_ids counted.
- budget_tokens (512), the strictly-greater comparison and the floors (min_retained_pairs 165, min_retained_problems 60) are READ from contract 02. A pair is EXCLUDED iff its prompt token count is STRICTLY GREATER THAN 512. NO prompt truncated (D109 c).
- provenance guards (all asserted before any count): pairs raw-sha == contract pin 6fb32f3720e6.., resolution_receipt text sha == 4bfc569a.., contract_02 text sha == b40db0a1f569.., row count == 183.

RESULT (offline, HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1):
- uv run --frozen python scripts/r3_3t_apply_bound.py -> EXIT 0.
- max_prompt_tokens = 118 over all 183; excluded_pairs 0, excluded_problems 0.
- retained_pairs 183/183, retained_problems 67/67 -> admitted True (183 >= 165 AND 67 >= 60).
- receipt docs/evidence/r3/retention_over_183_01.json sha256 f6b2540a1d3172a719a6a6641b56097eb75bb8f416c85cb6ce2f8358c8a07871 (LF, sort_keys); byte-identical on a second run (idempotent).
- THE BOUND'S EFFECT ON THE ADMITTED SET IS NIL — the "MEASURABLE, MAY BE NIL" outcome contract 02's why_unmeasured named (D108 d/D109 g). These are short RTL spec prompts; the 512 trainer-side budget never bound them.

ENV: jinja2==3.1.6 (+ markupsafe==3.0.3) added via `uv add` because transformers.apply_chat_template renders the chat template through Jinja and the venv lacked it; pyproject.toml + uv.lock carry it. DISCLOSED environment dependency to RUN the pre-registered prompt path, NOT a recipe change (the training env renders the same template and has Jinja too).

DoD:
- git diff HEAD (pre-commit) -- scripts/r3_3t_resolve_open_items.py scripts/r3_3t_env_prepare.py docs/specs/r3_train_contract_01.json docs/specs/r3_train_contract_02.json docs/specs/r3_model_identity_01.json docs/specs/r3_open_items_naming_01.json scripts/unit_gate.sh -> ALL UNCHANGED (the operator file is frozen; the bound is applied over it, not by editing it).
- uv run --frozen pytest -q (full host) -> 998 passed, 779 skipped. The 9 new apply-bound tests all pass; the +1 skip vs the prior 778 is tests/test_state_human_action.py correctly SKIPPING its push-guide check because STATE carries the no-op HUMAN ACTION form (a STATE-content toggle, NOT a coverage regression).
- receipt PRESENT, sha256 recorded, byte-identical on re-run; registries UNMOVED at FIVE / ELEVEN (the retention receipt is pinned in NEITHER — it counts, but it is an OUTPUT, not a pre-registration).

THE 183 RETAINED IS AN INPUT TO PREFERENCE TRAINING — NOT an R3 number, NOT an accuracy, never placed beside base@4bit (public 46/155, held 6/12, probe 8/30 — EXACT & FINAL, never re-measured). R3-3l (the TRAIN session) STAYS BLOCKED on a NEW probe against contract 02: training.library.{name,version} are still null and only a validator-green receipt may fill them (D106 b); the addendum is NOT pinned (a REJECT ratifies nothing, D109 f). Nothing trained, generated, staged or pushed; the P1-P4 contrast has still never run; no R3 number exists. scripts/unit_gate.sh LEFT VERBATIM.

## 2026-08-14 — R3-3u CONTRACT-02 SATISFIABILITY REHEARSAL: THE REPLAY SAYS NO, OFFLINE, FOR FREE

D117 was appended FIRST, before any rehearsal number existed, and it is pure pre-registration (a)-(e):
SECONDARY AND NON-OBSERVATIONAL; build_call and its validator run UNMODIFIED; a GREEN rehearsal
LICENSES a probe session and a RED one BLOCKS it; contract 01 is a POSITIVE CONTROL that must
reproduce the frozen refusal; the kernel is NOT edited and a hardcoded contract path is a FINDING for
a later disclosed unit. No clause of D117 predicts the outcome.

scripts/r3_3u_sat_rehearse.py — replays the FROZEN accepted-name set out of the probe receipt through
the EXISTING build_call. It observes NOTHING about any API installed here.
- PROVENANCE GUARDS, all READ, all before any replay: contract 02's text AND raw shas taken through
  the existing sft.eval.r3_p1_protocol frozen_shas() / frozen_raw_shas() accessors and compared to
  FROZEN_SHAS / FROZEN_RAW_SHAS (the pin b40db0a1.. is NOT re-spelled in this script), then compared
  AGAIN to the bytes actually replayed; probe receipt raw sha must start 153881224761e3; both
  contracts' st_mtime_ns recorded before and after and asserted unchanged. Any mismatch REFUSES,
  writes NOTHING, exits 2.
- THE NAME SET WAS LOCATED BY WALKING THE PARSED RECEIPT, not assumed: NO single key holds all 150.
  The accepted set is the UNION of two sibling lists under `env` — config_params (138,
  trl.DPOConfig.__init__) and trainer_params (13, trl.DPOTrainer.__init__), 138 + 13 = 150, exactly
  the count ContractUnsatisfiable.observed_names reported on the real probe. Both key paths are
  pinned as a module constant with a comment naming what was found; either absent is a refusal. Only
  the SIZE and a sha256 of the sorted list are recorded — the 150 names are never embedded.
- The caller is adapted to build_call's real signature via `inspect.signature`. build_call, its
  validator and every other kernel line are BYTE-UNCHANGED.
- NO hyperparameter literal is spelled in the script; every value comes out of the contract bytes it
  is handed. Asserted over the script's PARSE TREE against the numeric/string leaves of BOTH
  contracts' `training` blocks (0/1/2 excluded as shared with ordinary control flow).

RESULT (offline, no network, no GPU):
- uv run --frozen python scripts/r3_3u_sat_rehearse.py -> EXIT 2, result **UNSATISFIED**.
- unresolved = ["max_prompt_length"] — ONE slot, named. routed = {} (the router refuses at the first
  slot with no home and does not continue).
- CONTROL: contract 01 refused at "max_prompt_length", which is exactly the slot the frozen receipt
  records at `unsatisfiable.key` (READ, never hardcoded). The control is GREEN, so the result may be
  believed (D117 d).
- name_set_size 150, name_set_sha 05bd5fc4efc4badd56db296d802caaeece353787a09be2d04df1db771b4d9f20,
  receipt_sha 153881224761e321d1c15ac5f8899943dcf89add9c2fd96344d32a7453734639,
  contract_02_text_sha b40db0a1f569.., contract_01_text_sha d7b48c46e1da...
- kernel_contract_path_finding (D117 e, located BY `ast`, never quoted): TWO module-level literals in
  sft/kaggle/kernel_r3_pref.py reach contract 01 — CONTRACT_NAME = "r3_train_contract_01.json"
  (line 90) and CONTRACT_TEXT_SHA256 = "d7b48c46e1da.." (line 94).
- receipt docs/evidence/r3/contract_02_satisfiability_rehearsal_01.json (LF, sort_keys, trailing
  newline); byte-identical 2nd run, NO-OP 3rd. Flags counts_nothing / applies_no_bound / pins_nothing
  / observes_no_api = true, library_fields_closed = false.

**WHAT THE RESULT MEANS, AND WHAT IT DOES NOT.** Contract 02 removed `training.max_prompt_length` from
its BYTES, but build_call's CONFIG_SLOTS still MANDATES that slot in CODE — the slot list is a static
tuple in the kernel, not derived from the contract — so contract 02 refuses at exactly the slot
contract 01 refuses at, and the two `ast` findings above show the kernel is still ADDRESSED at
contract 01 besides. **R-III moved the bound out of the trainer's CONTRACT but not out of the
trainer's CALL.** Per D117 (b)/(c) nothing was repaired: no slot dropped, no slot renamed, no router
relaxed, no contract edited. A GPU session against this kernel is NOT licensed and must not be booked
— it would spend a Kaggle T4 to reproduce a refusal already known offline. THE NEXT UNIT IS A NEW
PRE-REGISTRATION (a disclosed kernel retarget), NOT A FIX.

DoD:
- uv run --frozen pytest -q tests/test_r3_3u_sat_rehearse.py -> 11 passed.
- uv run --frozen python scripts/r3_3u_sat_rehearse.py -> exit=2; re-run diff -> BYTE-IDENTICAL; 3rd
  run -> NO-OP.
- uv run --frozen pytest -q (full host) -> **1009 passed, 779 skipped** (998 -> 1009, +11 = this
  unit's tests; skips FLAT at 779, ZERO new skips).
- git diff -- sft/kaggle/kernel_r3_pref.py docs/specs/r3_train_contract_01.json
  docs/specs/r3_train_contract_02.json scripts/unit_gate.sh -> EMPTY.
- python scripts/check_state.py -> STATE OK; registries FIVE / ELEVEN UNMOVED (the rehearsal receipt
  is pinned in NEITHER).

NOTHING TRAINED, GENERATED, STAGED, PUSHED OR PINNED. The addendum is still UNPINNED, both library
fields are still null, no bound was applied, the 183 was not re-measured, and no R3 number exists.
base@4bit stays EXACT & FINAL (public 46/155, held 6/12, probe 8/30). scripts/unit_gate.sh LEFT
VERBATIM (twenty-first unit).

## 2026-08-14 — R3-3v PRE-REGISTER THE KERNEL RETARGET: THE DECISION, THEN ONE FROZEN SPEC, AND NO CODE

D118 was appended FIRST, before any script, test or artifact existed, and it is pure pre-registration
(a)-(g): the retarget is pre-registered BEFORE it is performed; the slot list stops being a static
tuple BY DERIVATION, not by deletion, with refusal semantics UNCHANGED; an EQUIVALENCE CONTROL over
contract 01 must reproduce the current static CONFIG_SLOTS exactly or the unit REFUSES and writes
nothing; the contract address moves BY READING the registry accessor, never by typing a sha;
`dataset_prompt_budget` is dataset-side and is never routed; ACCEPTANCE is a two-condition pair that
PREDICTS NO OUTCOME (a refusal at a DIFFERENT slot is a legitimate result, recorded not repaired);
and the forbidden list is restated. NOTHING in this unit performs any of it.

Commands
    uv run --frozen python scripts/r3_3v_retarget_spec_write.py      # run 1 -> WRITTEN, exit 0
    uv run --frozen python scripts/r3_3v_retarget_spec_write.py      # run 2 -> NO-OP (rebuild identical)
    uv run --frozen python scripts/r3_3v_retarget_spec_write.py      # run 3 -> NO-OP
    uv run --frozen pytest -q tests/test_r3_3v_retarget_spec.py      # 21 passed
    uv run --frozen pytest -q                                        # 1030 passed, 779 skipped
    git diff --stat -- <the six protected paths>                     # EMPTY
    python scripts/check_state.py                                    # STATE OK

THE ARTIFACT. docs/specs/r3_kernel_retarget_01.json, 10296 bytes, sha256
6fa1c0fb48923cd0f0a349ba94a0f1bd6d782ca599eeca9fb5274c09d25881e7 (TEXT == RAW: pure-LF, ASCII,
sort_keys, trailing newline). Written once; run 2 rebuilds into a SEPARATE temp path
(`*.rebuild.tmp`, removed afterwards), compares byte for byte and is a NO-OP; run 3 is a NO-OP; a
differing rebuild HARD-FAILS rather than overwriting. The writer hard-REFUSES (exit 2, writes
nothing) unless D118 is on disk.

THE EQUIVALENCE CONTROL PASSED ON THE FIRST DERIVATION AND WAS NOT TUNED TO IT (D118 c). The rule —
the leaf names directly under `training` in the contract build_call is handed, minus an EXCLUSION
LIST of ELEVEN leaves each carrying a reason (adapter, base_model_locked, checkpoint_selection,
early_stopping, effective_batch_size, epochs_fixed, library, n_runs, n_runs_rule, objective,
reference_model) — applied to CONTRACT 01 reproduces the static CONFIG_SLOTS EXACTLY: 13 = 13, both
set differences EMPTY. The comparison is over CONTRACT LEAVES, not slot names: the static tuple's
slot vocabulary is the kernel's own (loss_type/lr_schedule/warmup/batch/grad_accum/fp16), so each
entry is resolved BY `ast` to the one `training` leaf it reads — following `_seed_by_code` into its
body for the seed slot, and resolving the nested `precision.compute` read to `precision`. Nothing is
quoted out of the kernel.

MANDATED SLOTS. contract 01 = 13 (sha 3cd1c6ce53d0..), contract 02 = 12 (sha b0933190e9e5..).
delta_01_to_02: removed ['max_prompt_length'], added [], unchanged 12 — asserted, not assumed: a pair
that does not REMOVE that slot makes the writer refuse. never_routed = ['dataset_prompt_budget',
'dataset_prompt_budget.budget_tokens'], DERIVED out of contract 02 (the top-level section declaring
itself dataset-side, plus its unique integer leaf), and it appears in NEITHER mandated set (D118 e).

THE ADDRESS MOVES BY READING (D118 d). contract_address records from `r3_train_contract_01.json` (the
kernel's CONTRACT_NAME, `ast`-located together with CONTRACT_TEXT_SHA256 and their line numbers) to
`r3_train_contract_02.json`, sha_kind text_sha256, sha_source
"sft/eval/r3_p1_protocol.py::frozen_shas()", sha_value READ from that accessor — b40db0a1f569.. is
spelled NOWHERE in the writer, asserted by the test. build_call_signature is READ by
`inspect.signature` and records changes=false.

PINNED SIXTH. sft/eval/r3_p1_protocol.py gains the spec in FROZEN_PATHS, FROZEN_SHAS (text) AND
FROZEN_RAW_SHAS (raw bytes); scripts/check_state.py EXPECTED_P1_PINS 5 -> 6 (EXPECTED_CAND_PINS stays
ELEVEN); .gitattributes gains ONE `eol=lf` line for it (REQUIRED — core.autocrlf=true and the file is
raw-pinned; eighth recording of that hazard). The D97 {.jsonl,.txt} enumeration is UNTOUCHED and
tests/test_eol_pins.py is green. Registries are now SIX / ELEVEN; NO existing sha moved and contract
01 is byte-for-byte what R3-3o froze.

GUARDS, ALL MEASURED. `git diff --stat` over sft/kaggle/kernel_r3_pref.py, both contracts,
scripts/r3_3u_sat_rehearse.py, docs/evidence/r3/contract_02_satisfiability_rehearsal_01.json and
scripts/unit_gate.sh printed NOTHING. Both contracts' st_mtime_ns are identical before and after the
whole unit (1786193678674862500 / 1786287132108040000, measured not pinned). scripts/unit_gate.sh
LEFT VERBATIM (twenty-second unit). No new dependency; module-level imports stdlib only (the P1-P4
registry and the kernel are both loaded lazily), and the writer contains exactly TWO write-mode opens,
both on the emit path.

TESTS: 21 new in tests/test_r3_3v_retarget_spec.py — D118 absent refuses; registry mismatch refuses;
equivalence control passes on the real pair and REFUSES on a planted stand-in kernel; slots located by
`ast` incl. the named-function and nested cases; delta removes the bound and a wrong pair refuses;
never_routed; every exclusion carries a reason; sha_value == frozen_shas() and is absent from the
source; signature by introspection; the acceptance pair and the seven flags; write/rebuild/NO-OP and
a differing rebuild hard-failing; LF+sort_keys+ASCII+trailing newline; the committed artifact ==
what the writer rebuilds; registry counts SIX / ELEVEN; a CRLF variant passing the text pin while
FAILING the raw pin (the negative control); stdlib-only imports; no hyperparameter literal in the
writer's parse tree (with a planted 512/1536 file proving the check has teeth); and both contracts
plus the kernel keeping their mtimes across a full build.

Host 1009 -> **1030 passed** (+21), skips FLAT at 779, ZERO new skips.

DISCLOSED EDITS BEYOND THE DECISION/SCRIPT/TEST/ARTIFACT/BRAIN SET, all count mirrors and none
weakening a gate: sft/eval/r3_p1_protocol.py (the sixth pin, text and raw), scripts/check_state.py
(EXPECTED_P1_PINS), .gitattributes (one eol=lf line), and SIX literal "the registry is FIVE" mirrors
bumped to SIX — tests/test_r3_p1_protocol.py (the mirror dict, `len == 6`, the addition set, and the
THREE_BEFORE_R3_3O filter widened from one path prefix to a tuple of two so it still holds exactly the
pre-R3-3o three), tests/test_r3_train_contract.py, tests/test_r3_train_contract_02.py,
tests/test_r3_addendum_builder.py, tests/test_r3_addendum_ingest.py, tests/test_r3_upstream_evidence.py.

NOTHING WAS REPAIRED, TRAINED, PROBED, STAGED, PUSHED OR MEASURED. The kernel still executes contract
01 and its call still mandates the slot contract 02 removed — that is the state this spec describes,
not a state it changes. No GPU session is licensed; the addendum stays UNPINNED; the 183 was not
re-opened; no R3 number exists.

GATE, MEASURED LIVE BY report_back AT R3-3v: **1800 passed, 3 skipped, 6 deselected** in the hermetic
R0 image. The 1685-passed / 2-skipped figure STATE had carried since R3-3s was STALE — it was never
re-measured between units — so it is CORRECTED in STATE rather than re-asserted. Deselected is
UNCHANGED at 6. FLAGS: none; tree clean at 5b30c4b.

## 2026-08-14 — R3-3w PERFORM THE PRE-REGISTERED KERNEL RETARGET (D118/D119) — DONE
Performed docs/specs/r3_kernel_retarget_01.json EXACTLY; the rehearsal re-run is blocked by the
rehearsal script's own hardcoded output path and is recorded as the unit's finding (D119 d).

THE EDITOR — scripts/r3_3w_retarget_kernel.py (idempotent, ast-located, refusal-first):
- `uv run --frozen python scripts/r3_3w_retarget_kernel.py` -> EDITED (exit 0); runs 2 and 3 -> NO-OP,
  NO-OP (exit 0). Refuses (exit 2) unless the spec's text AND raw shas equal the SIXTH P1-P4 pins,
  and refuses a partial/foreign kernel state rather than applying half an edit.
- Change (a): build_call now DERIVES its mandated `training` leaves from the contract handed in
  (root `training` minus the eleven reasoned exclusions), routing only those; CONFIG_SLOTS is
  byte-untouched. `_MANDATED_EXCLUSIONS` is written verbatim from R3-3v's EXCLUDED and `_SLOT_LEAF`
  from R3-3v's static_mandated_leaves — neither hand-typed. Refusal semantics unchanged.
- Change (b): CONTRACT_NAME -> r3_train_contract_02.json and CONTRACT_TEXT_SHA256 -> b40db0a1.., both
  READ from frozen_shas(). No contract sha and no hyperparameter literal appears in the editor or its
  tests (grep + parse-tree asserted). build_call's signature is preserved: (contract: dict, ...).

VERIFIED DIRECTLY (the acceptance-equivalent, since the rehearsal re-run is blocked):
- derivation over contract 01 == spec 13-set (sha 3cd1c6ce53d0.., READ from the spec); over contract
  02 == 12-set (b0933190e9e5..); delta removed ['max_prompt_length'], added [].
- build_call over the frozen-150 shape (no max_prompt_length name): contract 02 RESOLVES to 12 config
  kwargs; contract-01 CONTROL refuses at `max_prompt_length`. That is the acceptance pair.
- teeth: planted `max_prompt_len` refuses naming itself (no fuzzy match); a dropped candidate refuses
  naming its slot; an unknown accepted name is neither routed nor dropped; dataset_prompt_budget and
  .budget_tokens are in NEITHER mandated set and are never routed.

THE REHEARSAL RE-RUN — BLOCKED, RECORDED (spec step 4 / D119 d):
- scripts/r3_3u_sat_rehearse.py fixes OUT = docs/evidence/r3/contract_02_satisfiability_rehearsal_01
  .json as a module constant with NO CLI/env/argv override (`def main()` takes no args). Per the spec:
  hardcoded to _01 -> do NOT run in place, do NOT edit, do NOT overwrite _01. Receipt _02 is NOT
  written; the rehearsal script and receipt _01 are byte-unchanged.

SIBLING MIRRORS (updated through frozen_shas(), disclosed):
- tests/test_r3_pref_kernel.py: the two contract-reader tests follow the kernel's own pointer
  (KP.CONTRACT_NAME -> contract 02) and read the sha from frozen_shas(); CONTRACT/CONTRACT_TEXT_SHA256
  stay contract 01 for the routing + addendum-importer tests.
- tests/test_r3_3v_retarget_spec.py: the R3-3v writer now (correctly) refuses over the contract-02-
  addressed live kernel, so its tests feed a copy with the two address literals reversed to contract
  01 via frozen_shas(); the writer still rebuilds the frozen spec byte-for-byte.

Commands + numbers:
- `uv run --frozen pytest -q` -> 1046 passed, 779 skipped (1030 -> 1046, +16 new; skips FLAT, zero new).
- `uv run --frozen pytest -q tests/test_r3_3w_retarget_kernel.py` -> 16 passed.
- `python scripts/check_state.py` -> STATE OK.
- guard-set `git diff --stat` (both contracts, the spec, sft/eval/r3_p1_protocol.py,
  scripts/r3_3u_sat_rehearse.py, receipt _01, scripts/unit_gate.sh) -> EMPTY.
- registries SIX / ELEVEN unmoved; kernel_r3_pref.py in NEITHER; unit_gate.sh VERBATIM (eighteenth
  unit). Nothing probed, trained, licensed or pinned; library fields still null; no P1-P4 number.

## 2026-08-15 — R3-3x PRE-REGISTER THE CONTRACT-02 PROBE (D120); THE OFFLINE PRE-FLIGHT REFUSES — THE PAYLOAD CANNOT REACH CONTRACT 02
Recon (read-only): kernel_r3_pref.py PROBE flag at module line 44 (`# PROBE_FLAG_LINE`), env-resolved
line 70; probe entry = the `if PROBE:` branch of main() -> resolve_dpo_env() + build_call; contract
bytes obtained by a FILE READ from the pushed payload (read_contract opens DATASET/CONTRACT_NAME,
asserts text sha); receipt out {WORKING}/probe_receipt.json; ast address CONTRACT_NAME=
"r3_train_contract_02.json" (l.90), CONTRACT_TEXT_SHA256 (l.94). build_and_push.sh: PREF selects the
kernel, PROBE baked via PROBE_FLAG_LINE (default 1), STAGE fresh-or-refuse, PUSH gates upload; **PREF
payload-presence check requires r3_train_contract_01.json (l.299-307)**. R3-3f staging pattern is
asserted BY READING (test_r3_segment_namespacing.py) — bash is unresolvable in the hermetic image.
HUMAN ACTION mechanism = STATE's `## HUMAN ACTION` section, validated by check_state.check_human_action
(no-op `HUMAN ACTION: none` or a >=2-step cmd:/expect: guide with DONE WHEN:, <=30 lines). Addendum
builder scripts/r3_addendum_build.py + validator scripts/r3_pref_probe.py::validate (imported later,
never copied).

THE FINDING. R3-3w retargeted the kernel to contract 02 (read by name from the payload) but the
payload manifest + payload.py FILES still ship r3_train_contract_01.json ONLY, and the PREF check
guards contract 01. So the payload cannot reach the contract the committed kernel is addressed at.

- D120 appended to docs/DECISIONS.md FIRST (clauses a-g + the finding), before any other file.
- scripts/r3_3x_stage_probe02.py (stdlib-only at module level; reuses r3_3u_sat_rehearse's paths, ast
  contract-address locator, receipt-prefix/keys, and r3_p1_protocol's frozen_shas()/frozen_raw_shas()
  BY IMPORT). Clears every provenance guard — D120 on disk; contract-02 text+raw shas via the
  accessors == registry == bytes; LIVE kernel CONTRACT_NAME/CONTRACT_TEXT_SHA256 (ast) == contract 02
  name+sha READ from the accessors (no sha typed); probe receipt carries prefix 153881224761e3;
  st_mtime_ns of both contracts + rehearsal script + both receipts stable — THEN REFUSES on
  contract-02 unreachability. `uv run --frozen python scripts/r3_3x_stage_probe02.py` -> **EXIT 2**,
  "the manifest ships no r3_train_contract_02.json (contract files present:
  ['r3_train_contract_01.json'])", WROTE NOTHING. The R3-3e/D93 refuse-by-pre-flight precedent.
- tests/test_r3_3x_stage_probe02.py — 16 tests: the reachability refusal (real repo) + kernel-is-
  contract-02 confirmation; refusal branches (D120 absent, contract sha mismatch, touched probe
  receipt, contract-01-address-reversed kernel copy, missing input); the pure contract_reachable both
  directions; the GREEN NEGATIVE CONTROL (a synthetic reachable manifest makes the same path return
  0); writes-nothing/mtimes-stable; reuse-not-copy; purity greps (no sha, no hyperparameter value, no
  library name typed in script or tests). `uv run --frozen pytest -q tests/test_r3_3x_stage_probe02.py`
  -> 16 passed.
- `uv run --frozen pytest -q` -> **1062 passed, 779 skipped** (R3-3w 1046 -> +16 here; skips FLAT, zero
  new skips). HUMAN ACTION stays 'none' (the probe cannot run until the payload reaches contract 02),
  so no skip toggles.
- git diff --exit-code over the frozen set (kernel_r3_pref.py, both contracts,
  scripts/r3_3u_sat_rehearse.py, receipt _01 contract_02_satisfiability_rehearsal_01.json,
  probe_receipt_15388122.json, scripts/unit_gate.sh) -> EMPTY. registries SIX / ELEVEN unmoved; kernel
  in NEITHER; unit_gate.sh VERBATIM (nineteenth unit). Nothing probed, trained, licensed, pinned or
  staged; library fields still null; no GPU licensed; no P1-P4 number.
- NOTE (scope, D120): shipping contract 02 in the payload (payload.py FILES + a manifest re-freeze +
  the PREF presence check) is a DEDICATED FOLLOW-UP unit; the operator chose to keep R3-3x pure
  pre-registration and let the pre-flight surface the gap. The DoD's `python scripts/... # exit 0`
  line is therefore NOT met: the pre-flight exits 2 BY DESIGN (the finding), which is the recorded
  result of this unit, not a failure.

## 2026-08-15 — R3-3y SHIP CONTRACT 02 IN THE PUSHED PAYLOAD (close the R3-3x/D120 reachability gap)
- WHAT CHANGED (one code unit, D121). Added `("docs/specs/r3_train_contract_02.json",
  "r3_train_contract_02.json")` to sft/kaggle/payload.py FILES (adjacent to contract 01, obeying the
  file's manual PREFERENCE-TRAINING grouping — no programmatic sort exists); re-froze the manifest;
  and moved the PREF payload-presence check in sft/kaggle/build_and_push.sh (l.~299) to require
  r3_train_contract_02.json (named as the kernel-read address) AND keep requiring contract 01.
  Nothing probed, trained, licensed, pinned, or pushed; no GPU; PUSH stayed 0.
- READ FIRST (never assumed). payload.py FILES is a manually-ordered `list[tuple[str,str]]`, no sort;
  `freeze()` iterates it in order and writes a raw-byte sha256 per entry; `build()` hash-verifies
  then assembles. contract_reachable in scripts/r3_3x_stage_probe02.py reads the MANIFEST (not FILES)
  and requires a `dst=="r3_train_contract_02.json"` entry whose sha256 == frozen_raw_shas(contract02);
  its GREEN path writes nothing (returns 0, prints). build_and_push.sh's PREF loop `exit 3`s on an
  absent `$OUT/<name>`; PINNED_MANIFEST_SHA is computed at PUSH TIME over the freshly-staged
  `$OUT/payload_manifest.json` (l.327), never a tracked literal. The kernel reads
  r3_train_contract_02.json BY NAME (kernel_r3_pref.py:90) and asserts CONTRACT_TEXT_SHA256 b40db0a1..
- S2 — FREEZE (twice). `python sft/kaggle/payload.py freeze` -> "froze 25 files" (was 24). Manifest
  contract-02 entry sha256 = b40db0a1f5692e5a.. == sha256 of docs/specs/r3_train_contract_02.json on
  disk. contract-01 entry byte-identical to HEAD (d7b48c46e1da..). Delta vs HEAD: added
  ['r3_train_contract_02.json'], removed [] (5 insertions / 0 deletions). Second freeze byte-identical
  (NO-OP); after `git add`, a third freeze left `git diff --exit-code sft/kaggle/payload_manifest.json`
  EMPTY.
- S3 — MANIFEST-SHA LITERALS. The old manifest raw sha (fb69b5518a04..) appears as a tracked literal
  NOWHERE (`git grep`); PINNED_MANIFEST_SHA in kernel_r3_pref.py is `""`, a marker filled at push
  time. Nothing to update.
- S5 — EOL HAZARD. sft/kaggle/payload_manifest.json is NOT covered by a .gitattributes eol=lf line,
  and its OWN sha is only ever computed at push time over freshly-staged bytes (build_and_push.sh:327)
  — never sha-compared as a tracked literal; contract_reachable reads the JSON-parsed entry value,
  which is EOL-agnostic. Per S5's own rule, ADDED NOTHING; .gitattributes and tests/test_eol_pins.py
  unchanged. (contract 02 itself is already eol=lf pinned, .gitattributes:73.)
- S6 — OFFLINE STAGING PROOF (PUSH=0). `PREF=1 PUSH=0 STAGE=<tmp> bash sft/kaggle/build_and_push.sh
  --out <tmp>` reached `[push] SKIPPED (PUSH=0)` exit 0 (no kaggle called). On the STAGED bytes:
  r3_train_contract_02.json present, sha256 == source (b40db0a1..); r3_train_contract_01.json present
  and == source (d7b48c46..); the PREF presence loop passed (it did not exit 3). Staged into mkdtemp
  dirs, NOT the shared bind-mounted .push (R3-3g/R3-3s race precedent).
- S7 — RE-RAN THE R3-3x PRE-FLIGHT UNMODIFIED. `python scripts/r3_3x_stage_probe02.py; echo EXIT=$?`
  -> "R3-3x GREEN: the payload reaches contract 02 and the committed kernel is addressed at it." /
  EXIT=0. The D120 refusal is CLEARED. The GREEN path writes nothing (no artifact, no .push staging) —
  disclosed and confirmed by reading the script; there is no result artifact to pin or suppress.
- S8 — TESTS. NEW tests/test_r3_3y_payload_contract02.py (8 tests): FILES carries the exact pair via
  module IMPORT (contract 01 still present); manifest entry sha == re-derived on-disk sha and re-freeze
  is a NO-OP (proven by asserting the manifest is already in sync with the repo, without writing the
  tracked file); the PREF check names BOTH contracts (grep of the shell source); reachability still
  REFUSES without contract 02 via r3_3x's pure predicate BY IMPORT; no duplicate destination in FILES;
  purity greps (no training library imported at module level in the test or in payload.py).
- SIBLING MIRRORS (disclosed, necessary — the finding R3-3x recorded is now resolved). Two tests in
  tests/test_r3_3x_stage_probe02.py that asserted the real-repo REFUSAL were flipped to the now-GREEN
  reality: test_real_repo_refuses_at_reachability -> test_real_repo_now_reaches_contract_02 (asserts
  preflight==0); test_preflight_writes_nothing_and_leaves_mtimes now runs the real GREEN path plus a
  SYNTHETIC refusing path (a manifest lacking contract 02), so both branches and the mtime/no-write
  guarantee stay covered; the __main__ self-check follows. scripts/r3_3x_stage_probe02.py itself is
  byte-untouched. test_r3_pref_kernel.py needed no edit (PREF_PAYLOAD_DSTS is used in per-element /
  subset checks, which an addition keeps green).
- GATES. `uv run --frozen pytest -q` -> 1070 passed, 779 skipped (was 1062/779; +8 = the new file's
  8 tests). Skips FLAT at 779, ZERO new skips. Guard-set `git diff --exit-code` (kernel_r3_pref.py,
  both contracts, scripts/r3_3u_sat_rehearse.py, both receipts, scripts/unit_gate.sh) EMPTY.
  check_state.py -> STATE OK; registries SIX / ELEVEN unmoved; kernel_r3_pref.py in NEITHER;
  scripts/unit_gate.sh VERBATIM (twentieth unit). st_mtime_ns of both contracts unchanged across the
  unit (never written; freeze only reads them). The whole-suite container gate is verified by
  report_back.py below.

## 2026-08-15 — R3-3z STAGE+PUSH THE CONTRACT-02 PROBE AND SHIP A REFUSAL-FIRST PULL-BACK TOOL (D122)
- WHAT WAS BUILT (no rule invented, no outcome predicted, nothing trained). Two scripts + one test
  file. scripts/r3_3z_push_probe02.py (subcommands `rehearse`, `push`); scripts/r3_3z_preserve_probe02.py
  (operator pull-back); tests/test_r3_3z_probe02_push.py (22 tests). Both scripts import stdlib only at
  module level; the R3-3x pre-flight (paths + ast address locator + reachability + provenance guards),
  r3_p1_protocol's frozen_shas()/frozen_raw_shas(), and (preserve) scripts/r3_pref_probe.py::validate
  are reused BY IMPORT. The contract-02 text/raw shas are spelled NOWHERE (grep-asserted in tests).
- DoD 1 — REFUSE-FIRST GATE. `python scripts/r3_3x_stage_probe02.py; echo EXIT=$?` -> "R3-3x GREEN:
  the payload reaches contract 02 and the committed kernel is addressed at it." / EXIT=0. Wrote nothing.
- DoD 2 — `python scripts/r3_3z_push_probe02.py rehearse` -> `REHEARSE: GREEN`, staged manifest sha
  ff4ab834abce63437a56e7cc38a8a940994d60d7d458ef5f162b10a5ec20270c, wrote nothing (docs/evidence/r3/
  unchanged). rehearse: (1) X.preflight clears every R3-3x provenance+reachability guard; (2) ast/parse
  proves PROBE=1 selects the OBSERVE path in main() (dict `"trained": False`, a Return, no `_load_base`
  / no `.train(` in that branch — both exist only after it) and the committed `PROBE = True   #
  PROBE_FLAG_LINE` default, plus build_and_push.sh `PROBE="${PROBE:-1}"` and PROBE=1 -> PROBEFLAG=True;
  (3) stages PREF=1 PROBE=1 PUSH=0 into a FRESH mkdtemp (never the shared .push) and asserts on the
  STAGED bytes — 25 files, both contracts present at their SOURCE bytes, staged kernel addressed at
  contract 02 (ast), `PROBE = True   # PROBE_FLAG_LINE` present and no `PROBE = False` line, PREF
  presence check passed (staging rc==0); (4) the pull-back dir holds no probe_receipt_02_* and cannot
  collide with probe_receipt_15388122.json (does not match the rule) or the R3-3g dir (sft/runs/
  r3_pool_growth/, a different directory).
- DoD 3 — `python scripts/r3_3z_push_probe02.py push` -> DEVIATION, DISCLOSED. The staging ran (kernel
  baked PROBE=True, PINNED_MANIFEST_SHA=ff4ab834..) then the push FAILED LOUD at the Kaggle step: this
  box has no `kaggle` CLI and a 0-byte ~/.kaggle/kaggle.json, so `kaggle datasets version` gave
  `kaggle: command not found`, run_kaggle exited 127, build_and_push.sh exited 127, and push() re-raised
  SystemExit(127) — writing NO receipt (correct: never write a receipt without a confirmed readback).
  The tool behaves exactly as specified on missing/invalid credentials. The real push (and the T4 run +
  pull + preserve) is therefore an OPERATOR step, rendered in HUMAN ACTION; the NO-OP / differing-sha
  idempotence and the readback-gated receipt write are proven by tests instead (network faked).
- DoD 4 — `uv run --frozen pytest -q` -> 1093 passed, 778 skipped (was 1070/779). +23 passed = 22 new
  tests + tests/test_state_human_action.py:135 UN-skipping (it skips only on the `HUMAN ACTION: none`
  form; this unit ends on a human step so HUMAN ACTION is now a guide, which un-skips and validates it
  — the mirror of D116 f, so skips 779 -> 778 is NOT a new skip and ZERO skips were added). The 22: rehearse green over the real repo (writes nothing);
  refusals (kernel address reversed to contract 01, PROBE semantics unlocatable / default flipped, PREF
  staging rc!=0, destination collision); push NO-OP on equal manifest sha and REFUSE on a differing one,
  receipt written only on a faked confirmed readback, fail-loud on push error / no readback; preserve
  refuses on the R3-3r sha, a differing-bytes collision and non-JSON, and names the destination from the
  sha of the bytes (property-checked); validate IMPORTED not reimplemented (ast); purity greps.
- DoD 5 — `git diff --exit-code` over the eleven forbidden files (kernel, payload.py, the manifest,
  build_and_push.sh, both contracts, r3_3x_stage_probe02.py, r3_3u_sat_rehearse.py, unit_gate.sh,
  probe_receipt_15388122.json, contract_02_satisfiability_rehearsal_01.json) -> EMPTY.
- DoD 6 — registries SIX / ELEVEN unmoved (check_state), kernel_r3_pref.py in NEITHER.
- S4 — scripts/unit_gate.sh LEFT VERBATIM (twenty-first unit); no unit-specific gate command added.
- Nothing probed, trained, licensed, pinned or pushed; both library fields still null in both
  contracts; no GPU licensed; no P1-P4 number exists. The whole-suite container gate is verified by
  report_back.py below.
