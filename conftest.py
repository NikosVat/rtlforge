"""Repo-root conftest. Its presence puts the repo root on sys.path so `import rtlforge` works.

Also the home for shared test helpers: it is the one module every test can import by name, and a
bash resolver duplicated across three test files is how D62 got missed twice.
"""
import os
import shutil
import subprocess
from pathlib import Path


def resolve_bash(script):
    """Locate a bash that can RUN `script`, explicitly — never by PATH order (D62).

    `shutil.which("bash")` on Windows normally resolves C:\\Windows\\System32\\bash.EXE, the WSL
    launcher. WSL cannot see `C:/Users/.../foo.sh` as a path and its docker socket is not Docker
    Desktop's, so PATH's bash turns a green run into a cannot-START failure that reads as a red
    one. Name the interpreter (GIT_BASH), probe the known installs, and FUNCTION-TEST each
    candidate against the very script it will be asked to run. Returns None when none can, so the
    caller can skip or fall back with a reason — never fail-by-cannot-start.
    """
    script = Path(script)
    seen, candidates = set(), []
    for c in (os.environ.get("GIT_BASH"),
              r"C:\Program Files\Git\bin\bash.exe",
              r"C:\Program Files (x86)\Git\bin\bash.exe",
              os.path.expandvars(r"%LOCALAPPDATA%\Programs\Git\bin\bash.exe"),
              shutil.which("bash")):
        if c and c not in seen and os.path.isfile(c):
            seen.add(c)
            candidates.append(c)
    for c in candidates:
        try:                    # the decisive probe: can THIS bash stat the script under test?
            p = subprocess.run([c, "-c", f'test -f "{script.as_posix()}"'],
                               capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            continue
        if p.returncode == 0:
            return c
    return None


NO_BASH_REASON = (
    "no bash can execute a Windows-path script: set GIT_BASH=<path to Git bash.exe> or install "
    "Git for Windows (WSL's C:\\Windows\\System32\\bash.EXE cannot, and is what PATH usually "
    "finds)")
