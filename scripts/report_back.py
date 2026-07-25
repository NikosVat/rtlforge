#!/usr/bin/env python3
"""End-of-unit REPORT BACK: universal close-out checks in one compact block.

Print-only (writes no files). Runs the checks, prints ONE block, and exits
non-zero if any FLAG is raised so the routine can't quietly pass on a red unit.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd, timeout=600):
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError as e:
        return 127, "", str(e)
    except subprocess.TimeoutExpired:
        return -1, "", "timed out"


def last_line(text, default=""):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else default


def main():
    # Windows consoles default to cp1252; the FLAG glyph would crash there.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    flags = []

    # 1. STATE -------------------------------------------------------------
    rc, out, err = run([sys.executable, str(ROOT / "scripts" / "check_state.py")])
    combined = out + err
    if rc == 0 and "STATE OK" in combined:
        state = "STATE OK"
    else:
        state = last_line(combined, "check_state failed")
        flags.append("STATE not OK")

    # 2. COMMIT / TREE -----------------------------------------------------
    _, short, _ = run(["git", "rev-parse", "--short", "HEAD"])
    short = short.strip() or "?"
    _, subj, _ = run(["git", "log", "-1", "--pretty=%s"])
    subj = subj.strip() or "(no commits)"
    _, porcelain, _ = run(["git", "status", "--porcelain"])
    tree = "clean" if not porcelain.strip() else "DIRTY"

    # 3. HOST pytest -------------------------------------------------------
    # The repo runs tests through uv (its deps live in the project venv, not the
    # host interpreter). Fall back to the host python only if uv is unavailable.
    if shutil.which("uv"):
        pytest_cmd = ["uv", "run", "--frozen", "pytest", "-q"]
    else:
        pytest_cmd = [sys.executable, "-m", "pytest", "-q"]
    rc, out, err = run(pytest_cmd)
    host = last_line(out) or last_line(err) or "(no output)"
    if rc == 0:
        pass  # all passed/skipped
    elif rc == 5:
        host = f"{host} (no tests collected)"  # a note, not a flag
    else:
        flags.append("HOST tests failed")

    # 4. UNIT GATE (optional) ---------------------------------------------
    gate_sh = ROOT / "scripts" / "unit_gate.sh"
    if gate_sh.exists():
        # cwd=ROOT; pass a POSIX relative path so Git-Bash on Windows doesn't
        # eat the backslashes of a native str(Path).
        rc, out, err = run(["bash", "scripts/unit_gate.sh"])
        gate = last_line(out) or last_line(err) or "(no output)"
        if rc != 0:
            flags.append("UNIT GATE failed")
    else:
        gate = "(none)"

    flags_str = "none" if not flags else "; ".join(f"⚠ {f}" for f in flags)

    print("=== REPORT BACK (auto) ===")
    print(f"unit:   {subj}")
    print(f"commit: {short}  tree: {tree}")
    print(f"state:  {state}")
    print(f"host:   {host}")
    print(f"gate:   {gate}")
    print(f"FLAGS:  {flags_str}")
    print("==========================")
    sys.exit(0 if not flags else 1)


if __name__ == "__main__":
    main()
