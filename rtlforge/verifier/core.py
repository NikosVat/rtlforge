"""RTLForge R0 hermetic verifier.

evaluate(rtl, testbench) -> VerifierResult with the 5-signal ladder:
    compiles < simulates < tests_passed ; synthesizes ; latches_inferred (penalty).

Design rules:
  * No network. Intended to run inside the Docker container under `--network none`.
  * Hard per-phase timeout; a hung simulation is KILLED (process group, SIGKILL).
  * Each call runs in a fresh temp dir -> idempotent, no shared state.
  * POSIX only (uses process groups). That's fine: it runs in the Linux container.

Testbench protocol (R0): a passing testbench prints a line containing RTLFORGE_PASS
and no line containing RTLFORGE_FAIL. This keeps pass/fail unambiguous for our fixtures.
"""
from __future__ import annotations

import os
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

PASS_TOKEN = "RTLFORGE_PASS"
FAIL_TOKEN = "RTLFORGE_FAIL"


@dataclass
class _Proc:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool


def _run(cmd, cwd, timeout):
    """Run cmd in its own process group; on timeout, SIGKILL the whole group."""
    p = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,  # new process group so we can kill children too
    )
    try:
        out, err = p.communicate(timeout=timeout)
        return _Proc(p.returncode, out, err, False)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out, err = p.communicate(timeout=5)
        except Exception:
            out, err = "", ""
        return _Proc(-int(signal.SIGKILL), out or "", err or "", True)


@dataclass
class VerifierResult:
    compiles: bool
    simulates: bool
    tests_passed: bool
    synthesizes: bool
    latches_inferred: bool
    timed_out: bool
    compile_log: str = ""
    sim_log: str = ""
    synth_log: str = ""

    def score(self) -> float:
        # Provisional coarse reward. Real reward shaping is deferred to R2/R3
        # (evaluate before optimize). Kept here only so downstream code has a scalar.
        s = 0.0
        s += 1.0 if self.compiles else 0.0
        s += 1.0 if self.simulates else 0.0
        s += 2.0 if self.tests_passed else 0.0
        s += 1.0 if self.synthesizes else 0.0
        s -= 1.0 if self.latches_inferred else 0.0
        return s


def evaluate(
    rtl: str,
    testbench: str,
    *,
    timeout_s: float = 10.0,
    iverilog_generation: str = "2012",
) -> VerifierResult:
    with tempfile.TemporaryDirectory(prefix="rtlforge_") as tmp:
        d = Path(tmp)
        design = d / "design.v"
        tb = d / "tb.v"
        design.write_text(rtl)
        tb.write_text(testbench)
        vvp_out = d / "sim.vvp"

        # 1. compile (design + testbench). -g2012 so $fatal etc. are available.
        cc = _run(
            ["iverilog", f"-g{iverilog_generation}", "-o", str(vvp_out),
             str(design), str(tb)],
            cwd=d,
            timeout=timeout_s,
        )
        compiles = (cc.returncode == 0) and not cc.timed_out
        compile_log = cc.stdout + cc.stderr

        # 2. simulate  &  3. tests
        simulates = False
        tests_passed = False
        sim_log = ""
        sim_timed_out = False
        if compiles:
            sv = _run(["vvp", str(vvp_out)], cwd=d, timeout=timeout_s)
            sim_timed_out = sv.timed_out
            sim_log = sv.stdout + sv.stderr
            # Runtime failure = crash / nonzero exit / $fatal (belt-and-suspenders).
            _sim_all = (sv.stdout + sv.stderr).lower()
            runtime_ok = (sv.returncode == 0) and ("fatal" not in _sim_all)
            simulates = (not sv.timed_out) and runtime_ok
            tests_passed = (
                simulates
                and (PASS_TOKEN in sv.stdout)
                and (FAIL_TOKEN not in sv.stdout)
            )

        # 4. synthesize  &  5. latch  (independent path: reads DESIGN only, not the TB)
        yscript = (
            f"read_verilog -sv {design.name}; "
            "hierarchy -auto-top; proc; opt; stat"
        )
        ys = _run(["yosys", "-p", yscript], cwd=d, timeout=timeout_s)
        synth_log = ys.stdout + ys.stderr
        synthesizes = (ys.returncode == 0) and not ys.timed_out
        low = synth_log.lower()
        latches_inferred = synthesizes and (
            "$dlatch" in synth_log
            or "$_dlatch_" in low
            or "inferring latch" in low
            or "creating latch" in low
        )

        return VerifierResult(
            compiles=compiles,
            simulates=simulates,
            tests_passed=tests_passed,
            synthesizes=synthesizes,
            latches_inferred=latches_inferred,
            timed_out=(cc.timed_out or sim_timed_out),
            compile_log=compile_log,
            sim_log=sim_log,
            synth_log=synth_log,
        )
