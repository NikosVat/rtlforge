#!/usr/bin/env python3
"""End-of-unit REPORT BACK: universal close-out checks in one compact block.

Print-only (writes no files). Runs the checks, prints ONE block, and exits
non-zero if any FLAG is raised so the routine can't quietly pass on a red unit.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ is not a package
import session_hygiene  # noqa: E402


def unit_label(state_text, default):
    """The unit identity comes from STATE.md's stable 'Last unit:' line, NOT HEAD's
    commit subject. A housekeeping follow-up commit ('R3-2x: compact STATE.md ...')
    is a legitimate HEAD, but its subject must not relabel the unit whose work this
    close-out reports (the 700acbc / 9038ea4 mislabels). Fall back to the subject
    only when STATE.md carries no 'Last unit:' line."""
    m = re.search(r"(?m)^\s*Last unit:\s*(.+?)\s*$", state_text or "")
    return m.group(1).strip() if m else default


def _bash():
    """A bash that can RUN a Windows-path script and reach the SAME docker the shell uses.

    Mirrors tests/test_push_guard._resolve_bash (D62). Bare "bash" on Windows is WSL's
    C:\\Windows\\System32\\bash.EXE: it cannot open a Windows-path script, and its docker socket is
    not Docker Desktop's, so a green gate comes back as "failed to connect to the docker API".
    Name the interpreter, probe the known installs, fall back to PATH only last."""
    import os
    for c in (os.environ.get("GIT_BASH"),
              r"C:\Program Files\Git\bin\bash.exe",
              r"C:\Program Files (x86)\Git\bin\bash.exe",
              os.path.expandvars(r"%LOCALAPPDATA%\Programs\Git\bin\bash.exe")):
        if c and os.path.isfile(c):
            return c
    return shutil.which("bash") or "bash"


def run(cmd, timeout=600):
    try:
        # text=True alone decodes with the ANSI codepage (cp1252 here), so any non-latin-1 glyph a
        # child prints — an en dash in STATE's Phase line was enough — raised UnicodeDecodeError in
        # the reader THREAD, leaving stdout None and crashing the report itself. Decode as UTF-8.
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError as e:
        return 127, "", str(e)
    except subprocess.TimeoutExpired:
        return -1, "", "timed out"


def last_line(text, default=""):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else default


# ---------------------------------------------------------------- BRAIN INQUIRIES (R3-2t)
INQUIRIES = ROOT / "docs" / "inquiries.txt"
INQ_BODY = re.compile(r"^[a-z][a-z0-9_.]{0,39}: \S.{0,116}$")
INQ_MAX = 12


def read_inquiries(path=INQUIRIES, unit_id=None):
    """The unit's answers back to the brain chat. Returns (body_lines, flag).

    READ ONLY — this function never writes, creates or repairs the file; a malformed channel is
    reported, never fixed, or the answers would be the reporter's rather than the unit's.

    Contract: line 1 is exactly `unit: <unit id>` and must name the SAME unit STATE.md does, so
    last unit's answers can never be re-printed as this unit's. The body is either the single
    literal line `none` or 1..INQ_MAX lines matching INQ_BODY. body_lines is empty whenever there
    is nothing to print — including every flagged case, because printing an answer block that
    failed its own checks is worse than printing none.

    Line numbers in a MALFORMED flag are FILE line numbers (1-based), so they point at the offender.
    """
    path = Path(path)
    if not path.exists():
        return [], "inquiries: ABSENT"
    lines = path.read_text(encoding="utf-8").splitlines()
    m = re.match(r"^unit: (\S.*)$", lines[0]) if lines else None
    if not m:
        return [], "inquiries: MALFORMED (line 1)"
    named = m.group(1).strip()
    if unit_id and named != unit_id:
        return [], f"inquiries: STALE (file={named} state={unit_id})"
    body = lines[1:]
    if body == ["none"]:
        return [], None
    if not body:
        return [], "inquiries: MALFORMED (line 2)"
    if len(body) > INQ_MAX:
        return [], "inquiries: OVERLONG"
    for n, ln in enumerate(body, start=2):
        if not INQ_BODY.match(ln):
            return [], f"inquiries: MALFORMED (line {n})"
    return body, None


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
    try:
        state_text = (ROOT / "docs" / "STATE.md").read_text(encoding="utf-8")
    except OSError:
        state_text = ""
    unit = unit_label(state_text, subj)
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
        # R3-2s: NOT bare "bash". On Windows PATH finds C:\Windows\System32\bash.EXE (the WSL
        # launcher), which talks to WSL's own docker socket and reported a GREEN gate as
        # "failed to connect to the docker API at unix:///var/run/docker.sock". Same root cause
        # D62 found in the push-guard tests: name the interpreter, never trust PATH order.
        rc, out, err = run([_bash(), "scripts/unit_gate.sh"])
        gate = last_line(out) or last_line(err) or "(no output)"
        if rc != 0:
            flags.append("UNIT GATE failed")
    else:
        gate = "(none)"

    # 4b. BRAIN INQUIRIES — the unit's answers back to the planning chat. Read-only; a bad channel
    # is a FLAG, never a repair, and it counts toward the existing non-zero exit.
    unit_tok = session_hygiene.last_unit_token(state_text)
    inq_body, inq_flag = read_inquiries(INQUIRIES, unit_tok)
    if inq_flag:
        flags.append(inq_flag)

    flags_str = "none" if not flags else "; ".join(f"⚠ {f}" for f in flags)

    # 5. SESSION HYGIENE — is it safe to clear the code chat / open a fresh brain chat? ----
    try:
        results_text = (ROOT / "docs" / "RESULTS.md").read_text(encoding="utf-8")
    except OSError:
        results_text = ""
    sess = session_hygiene.compute(
        state_ok=(state == "STATE OK"),
        host_green=("HOST tests failed" not in flags),
        gate_green=("UNIT GATE failed" not in flags),
        flags_none=not flags,
        tree_clean=(tree == "clean"),
        head_is_unit=bool(unit_tok and unit_tok in subj),
        next_action_nonempty=session_hygiene.next_action_nonempty(state_text),
        results_entry_nonempty=session_hygiene.results_entry_nonempty(results_text),
        last_unit_matches=session_hygiene.last_unit_matches(state_text, results_text),
    )
    (cv, cr), (bv, br) = sess["clear"], sess["brain"]

    # No blank line between the two blocks: the inquiries are part of the same close-out report.
    if inq_body:
        print("=== BRAIN INQUIRIES ===")
        for ln in inq_body:
            print(ln)
        print("=======================")
    print("=== REPORT BACK (auto) ===")
    print(f"unit:   {unit}")
    print(f"commit: {short}  tree: {tree}")
    print(f"state:  {state}")
    print(f"host:   {host}")
    print(f"gate:   {gate}")
    print(f"FLAGS:  {flags_str}")
    print(f"clear code chat: {cv} — {cr}")
    print(f"new brain chat:  {bv} — {br}")
    print("==========================")
    sys.exit(0 if not flags else 1)


if __name__ == "__main__":
    main()
