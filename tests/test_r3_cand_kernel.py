"""R3-2v STEP 5 — the sampled kernel and its push wiring.

Two things this has to hold down. (1) The kernel introduces NO new or changed version pin: the
payload-resolution block — the mechanism that decides WHICH dataset version, and therefore which
requirements-train.lock.txt, a run executes against — is byte-copied from kernel_r3_baseline.py.
(2) The CAND push bakes its flag and aborts without it, and adding that path did not disturb ARM.

No torch, no transformers: everything the kernel does that is testable offline was moved into
sft/kaggle/cand_rows.py, so no host_only marker is needed and all of this runs in the R0 image.
The two staging tests shell out to build_and_push.sh with PUSH=0 (no kaggle CLI, no network) and
skip where bash cannot be resolved, reusing conftest's single resolver (D62).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import NO_BASH_REASON, resolve_bash   # the ONE explicit bash resolution (D62)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from sft.kaggle import cand_rows as CR  # noqa: E402

KDIR = ROOT / "sft/kaggle"
CAND = KDIR / "kernel_r3_cand.py"
BASELINE = KDIR / "kernel_r3_baseline.py"
SCRIPT = KDIR / "build_and_push.sh"
BASH = resolve_bash(SCRIPT)

PIN_START = 'PAYLOAD_SLUG = "rtlforge-sft-r2e"'
PIN_END = "_bootstrap_payload()\n"


def _text(p: Path) -> str:
    return p.read_text(encoding="utf-8").replace("\r\n", "\n")


def _pin_block(p: Path) -> str:
    """The payload-pin block: from PAYLOAD_SLUG through the _bootstrap_payload() call. This is what
    binds a run to ONE dataset version, hence to one lockfile — the only version pin a kernel
    carries (the library versions themselves live in requirements-train.lock.txt)."""
    t = _text(p)
    i = t.index(PIN_START)
    j = t.index(PIN_END, i) + len(PIN_END)
    return t[i:j]


# --- (1) the pin block --------------------------------------------------------------------------

def test_pin_block_is_byte_equal_to_the_baseline_kernel():
    assert _pin_block(CAND) == _pin_block(BASELINE)


def test_pin_block_is_also_byte_equal_to_kernel_r3():
    """All three kernels share it. If a fourth copy ever diverges, this is where it shows."""
    assert _pin_block(CAND) == _pin_block(KDIR / "kernel_r3.py")


def test_kernel_introduces_no_version_literal_of_its_own():
    """A `pkg==x.y.z` in the kernel would be a version pin outside the lockfile — a second source
    of truth for the stack, which is exactly what the manifest pin exists to prevent."""
    import re
    body = _text(CAND)
    assert not re.search(r"(?m)^\s*[A-Za-z0-9_.\-]+==\d", body)
    assert "requirements-train.lock.txt" not in body   # resolved via kernel_r2f._pip_install_lock


# --- markers -----------------------------------------------------------------------------------

def test_cand_kernel_carries_exactly_the_markers_the_cand_push_rewrites():
    import re
    body = _text(CAND)
    for marker in ("SMOKE_FLAG_LINE", "CAND_FLAG_LINE", "SHARD_FLAG_LINE",
                   "PINNED_MANIFEST_SHA_LINE"):
        assert len(re.findall(rf"(?m)^\S.*#\s*{marker}\s*$", body)) == 1, marker
    # ... and NOT the baseline's, which the cand branch of build_and_push.sh must not assert
    for marker in ("SCREEN_N_LINE", "ARM_FLAG_LINE"):
        assert not re.search(rf"(?m)^\S.*#\s*{marker}\s*$", body), marker


def test_kernel_identity_matches_its_filename():
    """build_and_push.sh derives the Kaggle id from KERNEL_UNIT and refuses a kernel whose identity
    announces a different script."""
    body = _text(CAND)
    assert 'KERNEL_UNIT = "R3-2v"' in body
    assert 'KERNEL_IDENTITY = f"[kernel] unit={KERNEL_UNIT} script=kernel_r3_cand.py"' in body


# --- cand_rows: the shared, torch-free contract surface -----------------------------------------

def test_cand_env_keys_match_the_screen_audit_reader():
    """Contract section 6 keeps the key NAMES (including `screen_n`) so r3_screen_audit's existing
    provenance reader does not fork into two. Pinned by a test, not by an import: r3_screen_audit is
    an offline eval module and must not be dragged into the Kaggle payload."""
    from sft.eval import r3_screen_audit as A
    assert tuple(CR.CAND_ENV_KEYS) == tuple(A.ENV_KEYS)
    assert set(CR.CAND_ENV_KEYS_ALL) == set(A.ENV_KEYS) | {"run_id"}
    assert len(CR.CAND_ENV_KEYS_ALL) == 12


def test_banner_carries_path_cand_and_the_run_id():
    line = CR.banner(run_id="abc", n_rows=656, kernel_script="kernel_r3_cand.py")
    assert line.startswith("[mode] ") and "path=cand" in line and "run_id=abc" in line
    assert "kernel_script=kernel_r3_cand.py" in line


def test_seed_is_derived_not_accepted_from_the_caller():
    """A caller cannot stamp a seed outside the pre-registered sampled band."""
    for idx in range(CR.K):
        row = CR.cand_row(prompt_id="p", candidate_idx=idx, completion="c", source="original",
                          family="f", run_id="r", load_config=CR.R3_ARM_LOAD_CONFIG)
        assert row["seed"] == CR.SAMPLING_SEED + idx
        assert CR.SAMPLING_SEED <= row["seed"] < CR.SAMPLING_SEED + CR.K
    with pytest.raises(ValueError):
        CR.cand_row(prompt_id="p", candidate_idx=CR.K, completion="c", source="original",
                    family="f", run_id="r", load_config=CR.R3_ARM_LOAD_CONFIG)


def test_row_echoes_decode_and_load_config():
    row = CR.cand_row(prompt_id="p", candidate_idx=0, completion="c", source="original",
                      family="f", run_id="r", load_config=CR.R3_ARM_LOAD_CONFIG)
    assert row["path"] == "cand"
    assert row["decode"] == CR.R3_SAMPLING_DECODE and row["decode"]["do_sample"] is True
    assert row["load_config"] == CR.R3_ARM_LOAD_CONFIG
    assert row["load_config"]["double_quant"] is False


def test_engagement_edges():
    def rows(per_problem_distinct, n=10):
        out = []
        for p in range(n):
            d = per_problem_distinct[p]
            for i in range(CR.K):
                out.append({"prompt_id": f"p{p}", "completion": f"c{i % d}"})
        return out
    assert CR.engagement(rows([1] * 10))["ok"] is False          # every problem flat
    assert CR.engagement(rows([2] + [1] * 9))["ok"] is False     # 0.1 engaged
    assert CR.engagement(rows([1] + [2] * 9))["ok"] is True      # exactly 0.90
    assert CR.engagement(rows([8] * 10))["distinct_ratio"] == 1.0
    assert CR.engagement([])["ok"] is False                      # no rows is not "engaged"


# --- (2) push wiring ---------------------------------------------------------------------------

@pytest.mark.skipif(BASH is None, reason=NO_BASH_REASON)
def test_cand_staging_bakes_the_flag(tmp_path):
    proc = subprocess.run(
        [BASH, SCRIPT.as_posix(), "--out", (tmp_path / "payload").as_posix()],
        cwd=ROOT, env={**os.environ, "CAND": "1", "PUSH": "0"},
        capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = proc.stdout + proc.stderr
    assert "[stage] CAND = True   # CAND_FLAG_LINE" in out
    assert "kernel_r3_cand.py" in out and "MODE: CAND" in out


@pytest.mark.skipif(BASH is None, reason=NO_BASH_REASON)
def test_cand_staging_bakes_the_shard_flag(tmp_path):
    """R3-2w-a: SHARD is BAKED for the same reason CAND is — a Kaggle session inherits no operator
    environment, so an env-only SHARD would silently run the WHOLE 82-problem selection in a session
    budgeted for half of it."""
    proc = subprocess.run(
        [BASH, SCRIPT.as_posix(), "--out", (tmp_path / "payload").as_posix()],
        cwd=ROOT, env={**os.environ, "CAND": "1", "SHARD": "0/2", "PUSH": "0"},
        capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = proc.stdout + proc.stderr
    assert "[stage] CAND = True   # CAND_FLAG_LINE" in out
    assert '[stage] SHARD = "0/2"   # SHARD_FLAG_LINE' in out
    assert "MODE: CAND SHARD=0/2" in out


@pytest.mark.skipif(BASH is None, reason=NO_BASH_REASON)
def test_cand_staging_refuses_a_malformed_shard(tmp_path):
    proc = subprocess.run(
        [BASH, SCRIPT.as_posix(), "--out", (tmp_path / "payload").as_posix()],
        cwd=ROOT, env={**os.environ, "CAND": "1", "SHARD": "banana", "PUSH": "0"},
        capture_output=True, text=True, timeout=300)
    assert proc.returncode == 2, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "malformed" in proc.stderr


@pytest.mark.skipif(BASH is None, reason=NO_BASH_REASON)
def test_unsharded_cand_staging_is_unchanged(tmp_path):
    """REGRESSION: omitting SHARD must stage the R3-2v behaviour byte-for-byte — an empty flag."""
    proc = subprocess.run(
        [BASH, SCRIPT.as_posix(), "--out", (tmp_path / "payload").as_posix()],
        cwd=ROOT, env={**os.environ, "CAND": "1", "PUSH": "0"},
        capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert '[stage] SHARD = ""   # SHARD_FLAG_LINE' in proc.stdout + proc.stderr


@pytest.mark.skipif(BASH is None, reason=NO_BASH_REASON)
def test_arm_staging_still_emits_arm_flag_line_unchanged(tmp_path):
    """REGRESSION: adding the CAND branch must not have moved the ARM path."""
    proc = subprocess.run(
        [BASH, SCRIPT.as_posix(), "--out", (tmp_path / "payload").as_posix()],
        cwd=ROOT, env={**os.environ, "ARM": "1", "PUSH": "0"},
        capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = proc.stdout + proc.stderr
    assert "[stage] ARM = True   # ARM_FLAG_LINE" in out
    assert "[stage] SCREEN_N = 0   # SCREEN_N_LINE" in out
    assert "kernel_r3_baseline.py" in out


@pytest.mark.skipif(BASH is None, reason=NO_BASH_REASON)
def test_cand_push_aborts_when_the_flag_line_is_absent(tmp_path):
    """Mirrors ARM: a kernel without the marker cannot have its run mode pinned, so the push dies
    rather than shipping a kernel whose mode is decided by a silent sed no-op."""
    proc = subprocess.run(
        [BASH, SCRIPT.as_posix(), "--out", (tmp_path / "payload").as_posix()],
        cwd=ROOT, env={**os.environ, "CAND": "1", "PUSH": "0",
                       "KERNEL": "kernel_r3_baseline.py"},   # carries no CAND_FLAG_LINE
        capture_output=True, text=True, timeout=300)
    assert proc.returncode == 3, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "CAND_FLAG_LINE" in proc.stderr


@pytest.mark.skipif(BASH is None, reason=NO_BASH_REASON)
def test_cand_refuses_to_combine_with_arm(tmp_path):
    proc = subprocess.run(
        [BASH, SCRIPT.as_posix(), "--out", (tmp_path / "payload").as_posix()],
        cwd=ROOT, env={**os.environ, "CAND": "1", "ARM": "1", "PUSH": "0"},
        capture_output=True, text=True, timeout=300)
    assert proc.returncode == 2
    assert "contradictory" in proc.stderr


def test_cand_artifacts_ship_in_the_payload():
    """kernel_r3_cand imports cand_rows at module level and reads the selection from DATASET; an
    unshipped import is the ModuleNotFoundError that killed the R3-2d session."""
    import json
    man = json.loads((KDIR / "payload_manifest.json").read_text(encoding="utf-8"))
    srcs = {e["src"] for e in man["files"]}
    assert "sft/kaggle/cand_rows.py" in srcs
    assert "sft/data/r3_cand_selected_ids.json" in srcs
