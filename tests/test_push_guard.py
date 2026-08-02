"""R3-2g — a push that REPORTS success must have UPLOADED the staged file, or exit non-zero.

THE FAILURE THIS REPRODUCES (R3-2f session, verbatim behaviour): `SMOKE=1 PUSH=1 bash
sft/kaggle/build_and_push.sh` gated the push on a kaggle.json that was absent, printed
"No push" and exited 0 — uploading NOTHING. Kaggle then ran the stale R2f-era kernel still
resident under the committed metadata id. Exit 0 masked ZERO pushes, so every case below
asserts on the fake CLI's RECORDED INVOCATIONS and its stored upload, never on the exit code
alone: an exit code cannot tell you whether bytes moved.

No network. `kaggle` is a POSIX-sh stub on PATH that (i) records every invocation, (ii) mirrors
the real CLI's credential check and its refusal to push a code_file that does not exist, and
(iii) stores then returns the uploaded script, so the post-push readback compares real bytes.
"""
import json
import os
import shutil
import subprocess

import pytest

from sft.kaggle import preflight

ROOT = preflight.ROOT
SCRIPT = ROOT / "sft" / "kaggle" / "build_and_push.sh"
KDIR = ROOT / "sft" / "kaggle"
SENTINEL = "__USE_build_and_push.sh__"

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="the script under test is bash")

FAKE_KAGGLE = r'''#!/bin/sh
# Fake `kaggle` CLI (R3-2g tests). Records what it was asked to do, then behaves like the real
# thing on the two paths that matter: no credentials -> error without uploading; a code_file that
# is not on disk -> refuse. A successful push STORES the bytes; `kernels pull` returns them.
echo "$*" >> "$FAKE_LOG"
if [ ! -f "$KAGGLE_CONFIG_DIR/kaggle.json" ]; then
  echo "OSError: Could not find kaggle.json in $KAGGLE_CONFIG_DIR" >&2
  exit 1
fi
case "$1 $2" in
  "datasets version")
    exit 0 ;;
  "kernels push")
    [ -f kernel-metadata.json ] || { echo "kernel-metadata.json not found" >&2; exit 1; }
    cf=$(sed -n 's/.*"code_file"[^"]*"\([^"]*\)".*/\1/p' kernel-metadata.json)
    [ -f "$cf" ] || { echo "Source file not found: $cf" >&2; exit 1; }
    mkdir -p "$FAKE_STORE"
    cp "${FAKE_UPLOAD_AS:-$cf}" "$FAKE_STORE/held.py"
    echo "Kernel version successfully pushed" ;;
  "kernels pull")
    d=.
    while [ $# -gt 0 ]; do
      case "$1" in
        -p) d="$2"; shift 2 ;;
        *) shift ;;
      esac
    done
    [ -f "$FAKE_STORE/held.py" ] || { echo "kernel not found" >&2; exit 1; }
    mkdir -p "$d"
    # Model how the real pull materializes the file: FAKE_PULL_CRLF returns CRLF (Windows text-mode
    # write by the CLI); FAKE_PULL_MUTATE flips one REAL content byte (a genuine mismatch).
    python - "$FAKE_STORE/held.py" "$d/pulled.py" <<'PY'
import os, sys
b = open(sys.argv[1], "rb").read()
if os.environ.get("FAKE_PULL_MUTATE") == "1":
    b = (b"X" if b[:1] != b"X" else b"Y") + b[1:]
if os.environ.get("FAKE_PULL_CRLF") == "1":
    b = b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
open(sys.argv[2], "wb").write(b)
PY
    ;;
  *)
    echo "fake kaggle: unhandled invocation: $*" >&2; exit 2 ;;
esac
'''


class Run:
    """One build_and_push.sh invocation plus what the fake CLI recorded."""

    def __init__(self, proc, log: str, store):
        self.proc = proc
        self.calls = [ln for ln in log.splitlines() if ln.strip()]
        self.store = store

    @property
    def out(self) -> str:
        return self.proc.stdout + self.proc.stderr

    @property
    def pushes(self) -> list:
        return [c for c in self.calls if c.startswith("kernels push")]

    @property
    def uploaded(self) -> bool:
        return (self.store / "held.py").exists()


@pytest.fixture
def push(tmp_path):
    """Returns run(creds=..., **env) -> Run. Isolated PATH, creds dir, payload out dir."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "kaggle"
    fake.write_text(FAKE_KAGGLE, encoding="utf-8", newline="\n")
    fake.chmod(0o755)
    cfg, store, log = tmp_path / "kcfg", tmp_path / "store", tmp_path / "calls.log"
    cfg.mkdir()
    log.write_text("", encoding="utf-8")

    def run(creds: bool = True, **env_overrides) -> Run:
        if creds:
            (cfg / "kaggle.json").write_text('{"username":"t","key":"k"}', encoding="utf-8")
        env = dict(os.environ)
        env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
        env.update(KAGGLE_CONFIG_DIR=cfg.as_posix(), FAKE_LOG=log.as_posix(),
                   FAKE_STORE=store.as_posix(), READBACK_TRIES="2", READBACK_SLEEP="0")
        env.update({k: str(v) for k, v in env_overrides.items()})
        proc = subprocess.run(
            [BASH, SCRIPT.as_posix(), "--out", (tmp_path / "payload").as_posix()],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
        return Run(proc, log.read_text(encoding="utf-8"), store)

    return run


# --- (a) PUSH=1 without credentials: non-zero, named cause, ZERO pushes -----------------------

def test_push_without_credentials_fails_and_uploads_nothing(push):
    r = push(creds=False, PUSH=1, SMOKE=1)
    assert r.proc.returncode != 0, r.out
    assert "kaggle credentials not found at" in r.out and "PUSH=1 cannot proceed" in r.out, r.out
    # The point of the unit: not merely "it failed", but that nothing was uploaded and no push
    # was ever attempted-and-forgotten. The old script printed "No push" here and exited 0.
    assert r.pushes == [], r.calls
    assert not r.uploaded, "a credential-less run stored an upload"


# --- (b) PUSH=1 with credentials: readback cmp passes -> 0; a different file -> non-zero -------

def test_push_with_credentials_passes_readback(push):
    r = push(PUSH=1, SMOKE=1)
    assert r.proc.returncode == 0, r.out
    assert len(r.pushes) == 1, r.calls
    assert r.uploaded
    assert "[push] readback OK: Kaggle holds " in r.out, r.out
    # The staged (smoke-flagged, manifest-pinned) bytes are what Kaggle holds.
    staged = KDIR / ".push" / "kernel_r3_baseline.py"
    assert (r.store / "held.py").read_bytes() == staged.read_bytes()


def test_readback_mismatch_fails_even_though_the_cli_returned_zero(tmp_path, push):
    # Kaggle ends up holding a DIFFERENT script — the stale-kernel case. It still starts with an
    # identity line, so only a byte comparison catches it.
    other = tmp_path / "stale.py"
    other.write_text((KDIR / "kernel_r3.py").read_text(encoding="utf-8"), encoding="utf-8")
    r = push(PUSH=1, SMOKE=1, FAKE_UPLOAD_AS=other.as_posix())
    assert r.proc.returncode != 0, r.out
    assert "[push] readback mismatch: Kaggle holds a different script than was staged" in r.out
    assert len(r.pushes) == 1, r.calls   # the push HAPPENED; the verification is what failed


# --- CRLF: the readback is LF-normalized, and stays strict on a real content byte (D49) --------

def test_readback_passes_when_kaggle_returns_the_file_with_crlf(push):
    # The pulled file comes back CRLF (the kaggle CLI writing it text-mode on Windows) while the
    # staged file is LF. That is the false mismatch that failed every readback; the LF-normalized
    # guard must PASS — and prove it was line-endings only, not a weakened comparison.
    r = push(PUSH=1, SMOKE=1, FAKE_PULL_CRLF=1)
    assert r.proc.returncode == 0, r.out
    assert "[push] readback OK: Kaggle holds " in r.out and "LF-normalized" in r.out, r.out
    assert len(r.pushes) == 1, r.calls
    got = next((KDIR / ".push" / ".readback").glob("*.py"))
    pulled = got.read_bytes()
    staged = (KDIR / ".push" / "kernel_r3_baseline.py").read_bytes()
    assert b"\r\n" in pulled, "the fake did not actually return CRLF — test proves nothing"
    assert b"\r\n" not in staged, "the staged artifact must be canonical LF"
    assert pulled.replace(b"\r\n", b"\n") == staged   # identical once CR is stripped


def test_readback_still_fails_on_a_real_one_byte_change_even_with_crlf(push):
    # Normalization must not mask a genuine diff: one content byte differs AND the file is CRLF.
    r = push(PUSH=1, SMOKE=1, FAKE_PULL_CRLF=1, FAKE_PULL_MUTATE=1)
    assert r.proc.returncode != 0, r.out
    assert "[push] readback mismatch" in r.out, r.out
    assert len(r.pushes) == 1, r.calls   # push happened; verification correctly failed


# --- (c) metadata/kernel unit mismatch: non-zero BEFORE any push -------------------------------

def test_identity_mismatch_fails_before_any_push_call(push):
    bogus = KDIR / "kernel_r3g_probe.py"
    bogus.write_text(
        'KERNEL_UNIT = "R9-9"\n'
        'KERNEL_IDENTITY = f"[kernel] unit={KERNEL_UNIT} script=kernel_r3.py"\n'
        'SMOKE = False   # SMOKE_FLAG_LINE\n'
        'PINNED_MANIFEST_SHA = ""   # PINNED_MANIFEST_SHA_LINE\n', encoding="utf-8")
    try:
        r = push(PUSH=1, KERNEL=bogus.name)
    finally:
        bogus.unlink()
    assert r.proc.returncode != 0, r.out
    assert "unit/kernel mismatch" in r.out and "kernel_r3.py" in r.out, r.out
    assert r.calls == [], r.calls          # nothing was even asked of the CLI
    assert not r.uploaded


def test_a_kernel_without_a_unit_tag_cannot_derive_an_id(push):
    r = push(PUSH=1, KERNEL="payload.py")   # a host tool, not a kernel: no KERNEL_UNIT
    assert r.proc.returncode != 0, r.out
    assert "declares no KERNEL_UNIT" in r.out, r.out
    assert r.calls == [], r.calls


# --- (d) the raw push path (bare `kaggle kernels push` from sft/kaggle) -------------------------

def test_raw_push_from_sft_kaggle_is_refused_by_the_sentinel(push, tmp_path):
    """The second push path bypasses staging entirely: it would ship an unstaged, unpinned kernel
    under whatever id the committed metadata carried (how a baseline push landed on the R2f id)."""
    meta = json.loads((KDIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["code_file"] == SENTINEL, meta
    assert not (KDIR / SENTINEL).exists(), "the sentinel must NOT exist or the raw push succeeds"

    cfg = tmp_path / "kcfg2"
    cfg.mkdir()
    (cfg / "kaggle.json").write_text('{"username":"t","key":"k"}', encoding="utf-8")
    log = tmp_path / "raw.log"
    log.write_text("", encoding="utf-8")
    bin_dir = tmp_path / "bin"          # the fixture already wrote the fake kaggle here
    env = dict(os.environ)
    env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
    env.update(KAGGLE_CONFIG_DIR=cfg.as_posix(), FAKE_LOG=log.as_posix(),
               FAKE_STORE=(tmp_path / "store2").as_posix())
    proc = subprocess.run([BASH, "-c", "kaggle kernels push"], cwd=KDIR, env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0, proc.stdout + proc.stderr
    assert SENTINEL in proc.stdout + proc.stderr, proc.stdout + proc.stderr
    assert not (tmp_path / "store2" / "held.py").exists()


# --- PUSH=0 stays a real dry run, and cannot be reached when PUSH=1 ----------------------------

def test_push0_stages_and_says_so(push):
    r = push(PUSH=0)
    assert r.proc.returncode == 0, r.out
    assert "[push] SKIPPED (PUSH=0)" in r.out, r.out
    assert r.calls == [], r.calls


# --- R3-2o: the determinism-screen knob is staged, and cannot be paired with SMOKE -------------

def test_screen_n_is_rewritten_into_the_staged_kernel(push):
    """SCREEN_N reaches Kaggle the same way SMOKE does — rewritten into the STAGED copy and echoed,
    so the operator reads what will run instead of trusting an env var they cannot see on Kaggle."""
    r = push(PUSH=0, SCREEN_N=30)
    assert r.proc.returncode == 0, r.out
    assert "SCREEN_N = 30   # SCREEN_N_LINE" in r.out, r.out
    assert "SCREEN_N = 0   # SCREEN_N_LINE" not in r.out, r.out


def test_smoke_with_screen_n_is_refused(push):
    """SMOKE returns before the screen runs, so the pair would hand back a 2-row probe that looks
    like a 30-row screen. Refuse at push time, not after an hour of T4."""
    r = push(PUSH=0, SMOKE=1, SCREEN_N=30)
    assert r.proc.returncode != 0, r.out
    assert "contradictory" in r.out, r.out
    assert r.calls == [], r.calls


def test_dry_run_with_push1_is_refused(tmp_path):
    proc = subprocess.run(
        [BASH, SCRIPT.as_posix(), "--dry-run", "--out", (tmp_path / "p").as_posix()],
        cwd=ROOT, env={**os.environ, "PUSH": "1"}, capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert "contradictory" in proc.stdout + proc.stderr
