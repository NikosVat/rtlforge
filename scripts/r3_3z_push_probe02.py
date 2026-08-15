"""R3-3z -- STAGE AND PUSH THE CONTRACT-02 PROBE SESSION. rehearse (offline) + push (one networked step).

The payload now reaches contract 02 (R3-3y/D121) and the committed kernel is addressed at it
(R3-3w/D119), so a PROBE session against contract 02 is finally STAGEABLE. This does NOT invent a
rule, does NOT predict an outcome and does NOT train. It makes the pre-registered probe-02 session
(D120) actually runnable by the operator, refusal-first at every step.

  rehearse  OFFLINE, no network, exit 0 or refuse. Clears every R3-3x provenance + reachability
            guard BY IMPORT, proves PROBE=1 selects the OBSERVE path (trained=false, no weight load,
            no step) and is the safe default, then STAGES PREF=1 PROBE=1 PUSH=0 into a FRESH mkdtemp
            (never the shared .push -- the recorded concurrent-staging hazard) and asserts on the
            STAGED bytes. Writes NOTHING. Prints `REHEARSE: GREEN` + the staged manifest sha.
  push      the ONLY networked step. Re-runs the whole rehearse body; refuses if it is not green.
            Idempotent on docs/evidence/r3/probe02_push_receipt.json: same manifest sha -> NO-OP, a
            DIFFERENT one -> REFUSE (a silently re-pointed push is a finding). Otherwise invokes the
            existing push path (build_and_push.sh, PREF=1 PROBE=1 PUSH=1) UNMODIFIED, whose own STEP 2
            reads the pushed kernel back from Kaggle -- and writes the receipt ONLY on a confirmed
            readback. FAILS LOUD (non-zero) on missing/invalid credentials, a push error, or a
            readback mismatch. It never simulates a push.

NO contract-02 sha, NO hyperparameter value and NO library name is spelled here: the paths, the ast
contract-address locator and the reachability predicate come from scripts/r3_3x_stage_probe02.py BY
IMPORT, and contract 02's shas come from r3_p1_protocol's frozen_shas()/frozen_raw_shas() accessors
through that module. Module imports are stdlib only; the kernel and r3_p1_protocol are pulled in
lazily (through the imported pre-flight) so nothing heavy loads at import.
"""
import argparse
import ast
import datetime
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
STAGE_PROBE02 = HERE / "r3_3x_stage_probe02.py"


def _load(name, path):
    """Load a module from a file path -- the pre-flight is not on sys.path from the repo root, and its
    module-level imports (like this file's) are stdlib only."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Reuse the R3-3x pre-flight BY IMPORT: its path constants, its ast contract-address locator (via
# X.U), its pure reachability predicate and its provenance guards. Nothing is re-derived here and no
# pin or sha is re-spelled.
X = _load("r3_3x_stage_probe02", STAGE_PROBE02)
ROOT = X.ROOT
CONTRACT_01 = X.CONTRACT_01
CONTRACT_02 = X.CONTRACT_02
KERNEL = X.KERNEL
MANIFEST = X.MANIFEST
CONTRACT_02_KEY = X.CONTRACT_02_KEY
CONTRACT_02_PAYLOAD_NAME = X.CONTRACT_02_PAYLOAD_NAME              # r3_train_contract_02.json
CONTRACT_01_PAYLOAD_NAME = "r3_train_contract_01.json"           # a filename, not a sha
BUILD_AND_PUSH = ROOT / "sft" / "kaggle" / "build_and_push.sh"
EVID = ROOT / "docs" / "evidence" / "r3"
PUSH_RECEIPT = EVID / "probe02_push_receipt.json"
IMMUTABLE_RECEIPT = X.PROBE_RECEIPT                               # probe_receipt_15388122.json
# R3-3g pull-backs live under sft/runs/r3_pool_growth/, a DIFFERENT directory -- collision-free by
# construction. The preserve tool (S2) writes under EVID with this prefix; the count is a count.
R3_3G_PULLBACK_DIR = ROOT / "sft" / "runs" / "r3_pool_growth"
PROBE_RECEIPT_02_RE = re.compile(r"^probe_receipt_02_[0-9a-f]{12}\.json$")
EXPECTED_PAYLOAD_FILES = 25   # the manifest's file count (R3-3y: 25). A drift catch, not a sha.


class Refusal(SystemExit):
    """Exit 2 AND keep the reason -- a guard refusal owes the operator both a code and a message."""

    def __init__(self, message, code=2):
        super().__init__(code)
        self.message = message

    def __str__(self):
        return self.message


def _refuse(msg, code=2):
    message = f"R3-3z REFUSED: {msg} Nothing written; no probe is pushed and no GPU is licensed."
    print(message, file=sys.stderr, flush=True)
    raise Refusal(message, code)


def _resolve_bash():
    """The ONE bash resolver (conftest.resolve_bash, D62) -- reused, never a fourth copy of the idiom."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import conftest
    return conftest.resolve_bash(BUILD_AND_PUSH)


def _run_build_and_push(stage, out, push, extra_env=None):
    """Invoke the EXISTING push path UNMODIFIED: PREF=1 PROBE=1, PUSH=0 (rehearse) or 1 (push).

    `stage`/`out` None means "use build_and_push.sh's OWN defaults" ($KDIR/.push, $KDIR/dataset) --
    the canonical push path. Overriding STAGE with a Windows-style path would never string-match the
    script's POSIX $KDIR/.push and would trip its non-.push-override guard, so the real push leaves
    both at their defaults; only the offline rehearse points them at fresh temp dirs."""
    bash = _resolve_bash()
    if bash is None:
        _refuse("no bash can execute build_and_push.sh (set GIT_BASH or install Git for Windows) -- "
                "the staging path cannot be exercised.")
    env = dict(os.environ)
    env.update({"PREF": "1", "PROBE": "1", "PUSH": "1" if push else "0"})
    if stage is not None:
        env["STAGE"] = str(stage)
    if extra_env:
        env.update(extra_env)
    args = [bash, str(BUILD_AND_PUSH)]
    if out is not None:
        args += ["--out", str(out)]
    return subprocess.run(args, capture_output=True, text=True, env=env, cwd=str(ROOT))


# ---- PROBE semantics: PROBE=1 is OBSERVE-only and is the safe default (D105) --------------------

def kernel_probe_semantics(kernel_path):
    """(ok, detail). Locate BY ast that the kernel's OBSERVE path (`if PROBE:` in main) records
    trained=false and RETURNS, loads no weights and takes no step, and that its committed default is
    the safe side. If the OBSERVE path cannot be located, ok is False -- the caller REFUSES."""
    src = kernel_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return False, f"kernel does not parse: {e}"
    # committed default: the PROBE flag line reads True (the safe, observe side).
    if not re.search(r"(?m)^PROBE = True\s+# PROBE_FLAG_LINE\s*$", src):
        return False, "the committed `PROBE = True   # PROBE_FLAG_LINE` default is not present -- the safe side is not the default"
    main = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"), None)
    if main is None:
        return False, "kernel has no main()"
    if_probe = next((n for n in main.body
                     if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "PROBE"),
                    None)
    if if_probe is None:
        return False, "kernel main() has no top-level `if PROBE:` branch -- the OBSERVE path cannot be located"
    observe = ast.get_source_segment(src, if_probe) or ""
    if '"trained": False' not in observe:
        return False, "the OBSERVE branch does not record trained=false"
    if not any(isinstance(n, ast.Return) for n in ast.walk(if_probe)):
        return False, "the OBSERVE branch does not RETURN -- it could fall through into training"
    if "_load_base" in observe or ".train(" in observe:
        return False, "the OBSERVE branch loads weights or takes a step -- it is not observe-only"
    # and the TRAIN work exists, only AFTER the observe return (so PROBE=1 gates it out).
    if "_load_base(" not in src or "trainer.train(" not in src:
        return False, "the kernel has no training work to gate -- PROBE cannot select between two paths"
    return True, "OBSERVE-only, trained=false, returns before any weight load or step; default is safe"


def sh_probe_semantics(sh_path):
    """(ok, detail). PROBE defaults to 1 (observe) and PROBE=1 bakes PROBE=True into the staged
    kernel. Read off build_and_push.sh -- the push path this tool invokes."""
    sh = sh_path.read_text(encoding="utf-8")
    if 'PROBE="${PROBE:-1}"' not in sh:
        return False, "build_and_push.sh does not default PROBE to 1 (observe)"
    if '[ "$PROBE" = "1" ] && PROBEFLAG=True' not in sh:
        return False, "build_and_push.sh does not map PROBE=1 -> PROBEFLAG=True"
    if "# PROBE_FLAG_LINE" not in sh:
        return False, "build_and_push.sh does not rewrite the PROBE_FLAG_LINE marker"
    return True, "PROBE defaults to 1 and PROBE=1 bakes PROBE=True"


# ---- staged-bytes assertions --------------------------------------------------------------------

def assert_staged_bytes(stage_dir, out_dir, accessor_text, contract_02_name):
    """Assert on the STAGED bytes and return the staged manifest sha. Raises Refusal on any mismatch.

    Checks: the assembled payload lists EXPECTED_PAYLOAD_FILES files and holds each; both contracts
    are present at their SOURCE bytes; the staged kernel is addressed at contract 02; its PROBE marker
    reads True and no PROBE=False line remains (readback, not assumption)."""
    stage_dir, out_dir = pathlib.Path(stage_dir), pathlib.Path(out_dir)
    man_path = out_dir / "payload_manifest.json"
    if not man_path.is_file():
        _refuse(f"the staged payload has no payload_manifest.json at {out_dir}.")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    if len(files) != EXPECTED_PAYLOAD_FILES:
        _refuse(f"the staged manifest lists {len(files)} files, expected {EXPECTED_PAYLOAD_FILES}.")
    for e in files:
        if not (out_dir / e["dst"]).is_file():
            _refuse(f"the staged payload is missing {e['dst']} that the manifest declares.")
    # both contracts present at their source bytes
    for name, src in ((contract_02_name, CONTRACT_02), (CONTRACT_01_PAYLOAD_NAME, CONTRACT_01)):
        dst = out_dir / name
        if not dst.is_file():
            _refuse(f"the staged payload does not carry {name} -- the probe could not reach it.")
        if X._sha_raw(dst) != X._sha_raw(src):
            _refuse(f"the staged {name} bytes differ from the source {src.name}.")
    # the staged kernel is addressed at contract 02
    staged_kernel = stage_dir / KERNEL.name
    if not staged_kernel.is_file():
        _refuse(f"the staged kernel {KERNEL.name} is not at {stage_dir}.")
    addr = X._kernel_address(staged_kernel)
    if addr.get("CONTRACT_NAME") != contract_02_name:
        _refuse(f"the staged kernel's CONTRACT_NAME is {addr.get('CONTRACT_NAME')!r}, not "
                f"{contract_02_name!r} -- it is not addressed at contract 02.")
    if addr.get("CONTRACT_TEXT_SHA256") != accessor_text:
        _refuse("the staged kernel's CONTRACT_TEXT_SHA256 does not equal contract 02's text sha.")
    # PROBE marker reads 1 (True) and no train line remains -- readback, not assumption
    ksrc = staged_kernel.read_text(encoding="utf-8")
    if not re.search(r"(?m)^PROBE = True\s+# PROBE_FLAG_LINE\s*$", ksrc):
        _refuse("the staged kernel's PROBE marker does not read `PROBE = True` -- it would not observe.")
    if re.search(r"(?m)^PROBE = False\s+# PROBE_FLAG_LINE\s*$", ksrc):
        _refuse("the staged kernel still carries a `PROBE = False` marker line -- a TRAIN was staged.")
    return X._sha_raw(man_path)


def assert_dest_naming_clear(evid=EVID, immutable_receipt=IMMUTABLE_RECEIPT,
                             r3_3g_dir=R3_3G_PULLBACK_DIR):
    """The pull-back destination directory holds NO file matching the new-receipt naming rule, and the
    rule cannot collide with probe_receipt_15388122.json or any R3-3g pull-back destination."""
    evid = pathlib.Path(evid)
    if evid.is_dir():
        clashes = sorted(p.name for p in evid.iterdir() if PROBE_RECEIPT_02_RE.match(p.name))
        if clashes:
            _refuse(f"the pull-back directory already holds preserved probe-02 receipt(s): {clashes} "
                    "-- a probe-02 receipt already exists; do not overwrite it.")
    if PROBE_RECEIPT_02_RE.match(pathlib.Path(immutable_receipt).name):
        _refuse("the naming rule would collide with the byte-immutable probe_receipt_15388122.json.")
    if pathlib.Path(evid).resolve() == pathlib.Path(r3_3g_dir).resolve():
        _refuse("the pull-back directory equals the R3-3g pull-back directory -- names could collide.")


# ---- rehearse -----------------------------------------------------------------------------------

def rehearse(runner=_run_build_and_push):
    """OFFLINE. Guards, PROBE semantics, an offline stage into a fresh mkdtemp, the staged-bytes
    assertions and the pull-back naming check. Returns the staged manifest sha; writes nothing."""
    # 1. every R3-3x provenance + reachability guard, BY IMPORT (kernel address == contract 02, the
    #    contract-02 shas, the frozen probe receipt, mtimes stable, the payload reaches contract 02).
    try:
        X.preflight(X.default_ctx())
    except X.Refusal as e:
        _refuse(f"the R3-3x pre-flight refuses: {e}")
    ctx = X.default_ctx()
    accessor_text, contract_02_name = ctx.accessor_text, ctx.contract_02_name

    # 2. PROBE semantics: OBSERVE-only and the safe default, on both the kernel and the push path.
    ok, detail = kernel_probe_semantics(KERNEL)
    if not ok:
        _refuse(f"PROBE semantics could not be confirmed on the kernel: {detail}")
    ok, detail = sh_probe_semantics(BUILD_AND_PUSH)
    if not ok:
        _refuse(f"PROBE semantics could not be confirmed on build_and_push.sh: {detail}")

    # 3. stage PREF=1 PROBE=1 PUSH=0 into FRESH temp dirs (never the shared .push).
    stage = pathlib.Path(tempfile.mkdtemp(prefix="r3_3z_stage_"))
    out = pathlib.Path(tempfile.mkdtemp(prefix="r3_3z_out_"))
    try:
        proc = runner(stage, out, push=False)
        if proc.returncode != 0:
            _refuse("offline staging (PREF=1 PROBE=1 PUSH=0) failed rc="
                    f"{proc.returncode} -- the PREF payload-presence check or a marker readback did "
                    f"not pass:\n{proc.stderr.strip()}")
        staged_manifest_sha = assert_staged_bytes(stage, out, accessor_text, contract_02_name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(out, ignore_errors=True)

    # 4. the pull-back destination is clear and cannot collide.
    assert_dest_naming_clear()
    return staged_manifest_sha


# ---- push ---------------------------------------------------------------------------------------

def _utc_now():
    return (datetime.datetime.now(datetime.timezone.utc)
            .replace(microsecond=0).isoformat().replace("+00:00", "Z"))


def _write_receipt(path, obj):
    """LF, sort_keys, trailing newline. Written exactly once, on a confirmed readback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def push(runner=_run_build_and_push, pusher=None, receipt_path=PUSH_RECEIPT, rehearse_fn=rehearse):
    """The one networked step. rehearse first (refuse if not green), idempotence, then the real push
    with a readback-confirmed receipt. Returns 0."""
    pusher = pusher or runner
    staged_manifest_sha = rehearse_fn(runner=runner)
    contract_02_text_sha = X.default_ctx().accessor_text

    receipt_path = pathlib.Path(receipt_path)
    if receipt_path.is_file():
        prev = json.loads(receipt_path.read_text(encoding="utf-8"))
        prev_sha = prev.get("payload_manifest_sha256")
        if prev_sha == staged_manifest_sha:
            print(f"PUSH: NO-OP -- {receipt_path.name} already records this exact payload "
                  f"(manifest {staged_manifest_sha[:12]}..). Nothing re-pushed.")
            return 0
        _refuse(f"the existing {receipt_path.name} records payload manifest {str(prev_sha)[:12]}.. "
                f"but the freshly staged payload is {staged_manifest_sha[:12]}.. -- a silently "
                "re-pointed push is a finding, not a re-push.")

    # invoke the existing push path UNMODIFIED (PREF=1 PROBE=1 PUSH=1) at its OWN defaults (the
    # canonical $KDIR/.push stage and $KDIR/dataset payload) -- no path override to string-mismatch.
    proc = pusher(None, None, push=True)
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr, end="", file=sys.stderr)
        raise SystemExit(proc.returncode or 1)

    # the push path's own STEP 2 reads the kernel back from Kaggle; a confirmed readback prints
    # "readback OK: Kaggle holds <sha>". No such line -> no confirmed readback -> no receipt.
    readback = re.search(r"readback OK: Kaggle holds ([0-9a-f]{64})", proc.stdout or "")
    kernel_id = re.search(r"\(kernel ([^)]+)\)", proc.stdout or "")
    if not readback or not kernel_id:
        _refuse("the push returned 0 but its output carries no confirmed readback (a "
                "`readback OK: Kaggle holds <sha>` line and a kernel id) -- refusing to write a "
                "receipt for a push that was not read back.")

    receipt = {
        "slug": kernel_id.group(1),
        "kernel_version": readback.group(1),
        "payload_manifest_sha256": staged_manifest_sha,
        "contract_02_text_sha256": contract_02_text_sha,
        "pushed_at_utc": _utc_now(),
        "trained": False,
        "probe": True,
    }
    _write_receipt(receipt_path, receipt)
    print(f"PUSH: DONE -- {kernel_id.group(1)} pushed and read back "
          f"({readback.group(1)[:12]}..); receipt -> {receipt_path}. NOTHING trained; the operator "
          "runs it on the T4 and pulls the receipt (D120).")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rehearse", help="offline: prove the probe-02 push is stageable; write nothing")
    sub.add_parser("push", help="the one networked step: push PREF=1 PROBE=1 and receipt the readback")
    args = ap.parse_args(argv)
    if args.cmd == "rehearse":
        sha = rehearse()
        print(f"REHEARSE: GREEN -- PREF=1 PROBE=1 PUSH=0 stages clean, the payload reaches contract "
              f"02 and PROBE=1 observes only. Staged manifest sha {sha}. Nothing written; no GPU "
              "licensed. Run `push` to upload it.")
        return 0
    if args.cmd == "push":
        return push()
    return 0


if __name__ == "__main__":
    sys.exit(main())
