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
