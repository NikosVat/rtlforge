"""Kaggle dual-T4 entrypoint for RTLForge R3-2d — DTYPE-MATCHED BASE BASELINE. Human-triggered.

EVAL ONLY. NO TRAINING, NO ADAPTER, no candidate sampling. This kernel exists because R1c's
public pass@1 = 0.381 was measured with the base loaded UNQUANTIZED float16, while R3 generates
AND will be evaluated 4-bit NF4 (D38). The pre-registered P1/P3 criteria would therefore have
compared across load configs, confounding the arm with quantization. No R3 number exists yet, so
the baseline is re-measured NOW, under the arm's load config, and the verdict's referent is
amended before any result can be seen (D39).

DECODE IS THE FROZEN R1c GREEDY CONFIG, byte-identical: do_sample=False, max_new_tokens=1024
(kernel_r3.R3_EVAL_DECODE == grade_r2f.R1C_DECODE). The ONLY thing that changes between this
measurement and R1c's is the LOAD config — that is the entire point; changing anything else
would reintroduce a second confound.

TWO LEGS, in this order (Leg A is fully written BEFORE Leg B starts, so a session timeout still
leaves the REQUIRED artifact on disk):
  LEG A (required)  4-bit NF4, splits held(12) + public(155) + probe(30) = 197 completions.
                    This is the artifact r3_verdict reads as the baseline referent.
  LEG B (check)     float16 UNQUANTIZED, public only (155). Purpose: separate a QUANTIZATION
                    effect from LIBRARY DRIFT since R1c (the stack is now transformers 5.14.1 /
                    torch 2.10 / trl 1.9.1). If Leg B ~= 0.381 the delta A-vs-B is quantization;
                    if Leg B also moves, the stack drifted too and both must be said out loud.

Reuses, verbatim, the machinery that already exists — nothing here is a fork:
  kernel_r2f._preflight / _hw_check / _pip_install_lock / _dump_pip_freeze  (hash-pinned payload)
  kernel_r3._budget_or_abort  (throughput probe + GEN_BUDGET_HOURS abort)
  kernel_r3._render           (R1c chat-template parity)
  sft.preds_schema            (the id/split/completion row contract the grader reads)

OUTPUT: sft/data/r3_baseline_preds.jsonl — appended + flushed per completion (a killed session
leaves valid partial JSONL and a re-run resumes), every row tagged with its `leg` and the
`load_config` it was produced under. NO GRADING and NO VERDICT happen here: grading runs offline
in the hermetic verifier container afterwards (sft.eval.grade_r2f), which is where the
load-config parity assertion fires.
"""
# ---- RUN MODE (line rewritten by build_and_push.sh — do not reformat) ----
SMOKE = False   # SMOKE_FLAG_LINE
SCREEN_N = 0   # SCREEN_N_LINE
ARM = False   # ARM_FLAG_LINE
PINNED_MANIFEST_SHA = ""   # PINNED_MANIFEST_SHA_LINE
import datetime  # noqa: E402
import glob  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402

KERNEL_SCRIPT = "kernel_r3_baseline.py"
KERNEL_UNIT = "R3-2d"
KERNEL_IDENTITY = f"[kernel] unit={KERNEL_UNIT} script=kernel_r3_baseline.py"
# The kernel slug build_and_push.sh DERIVES from (KERNEL_UNIT, script stem) — recomputed here by the
# same rule so a run can NAME the Kaggle page it ran on without a push-time rewrite (R3-2q-a).
KERNEL_SLUG = re.sub(r"[^a-z0-9]+", "-",
                     f"rtlforge-{KERNEL_UNIT}-{KERNEL_SCRIPT[len('kernel_'):-3]}".lower()).strip("-")
# ---- RUN MODE, RESOLVED (R3-2q-b) -------------------------------------------------------------
# Hoisted above the bootstrap so the MODE BANNER can be the very first line on the run page. R3-2q-b
# root cause: run 2 was pushed with SCREEN_N baked to 0 and ran the 352-row BASELINE path. Nothing
# was wrong with the wiring — but nothing in the log said, in one readable line, which path was
# about to execute. Now the first thing the page shows is the answer.
SMOKE = os.environ.get("SMOKE", "1" if SMOKE else "0") not in ("", "0", "false", "False")
SCREEN_N = int(os.environ.get("SCREEN_N", "") or SCREEN_N)
# R3-2t: the ARM run — the SAME 197 Leg-A tasks under the SAME frozen greedy decode and the SAME
# R3_ARM_LOAD_CONFIG, written to its OWN artifact. BAKED by build_and_push.sh (ARM_FLAG_LINE) and
# env-overridable locally, exactly like SMOKE: a Kaggle session inherits no operator environment,
# so an env-only flag would silently never arrive — the R3-2q-b root cause, in reverse.
ARM = os.environ.get("ARM", "1" if ARM else "0") not in ("", "0", "false", "False")
# ONE run identity per session: the banner's run_id is the SAME uuid stamped onto every emitted row,
# so a log line and a copied-back artifact can be matched to each other (R3-2q-a made the rows
# provable; this makes the RUN they came from nameable).
RUN_ID = str(uuid.uuid4())
RUN_STARTED_UTC = (datetime.datetime.now(datetime.timezone.utc)
                   .replace(microsecond=0).isoformat().replace("+00:00", "Z"))
# `smoke` is NAMED rather than folded into `baseline`: it writes SMOKE_OUT_NAME, not OUT_NAME, and
# calling it "baseline" on the run page is exactly the confusion the banner exists to remove.
RUN_PATH = "smoke" if SMOKE else ("screen" if SCREEN_N else ("arm" if ARM else "baseline"))
# R3-2t: the arm is named by path= (RUN_PATH above), NOT by a new ARM= field. The banner's shape is
# pinned by tests/test_r3_screen_audit.py and tests/test_push_guard.py; path= is already the
# discriminator, so adding a field would churn a pinned contract to say something it already says.
MODE_BANNER = (f"[mode] SCREEN_N={SCREEN_N} path={RUN_PATH} kernel_script={KERNEL_SCRIPT} "
               f"run_id={RUN_ID}")

# FIRST EXECUTABLE STATEMENTS — ahead of the bootstrap and every sft import, so even an import-time
# crash is attributable to a NAMED kernel (R3-2f: the R3-2d session died on `ModuleNotFoundError:
# No module named 'sft'` with nothing in the log identifying which kernel had died). R3-2q-a added
# the __main__ guard so IMPORTING the kernel is silent (an offline verifier that imported it printed
# a spurious second banner); the guard sits here, so on a real run nothing changed.
if __name__ == "__main__":
    print(MODE_BANNER, flush=True)
    print(KERNEL_IDENTITY, flush=True)

# ---- BOOTSTRAP: put the payload on sys.path BEFORE any sft.* import (R3-2f) ------------------
# On Kaggle the pushed script is /kaggle/src/script.py and THE REPO DOES NOT EXIST — every sft.*
# module comes from the attached dataset. This cannot use _preflight: _preflight resolves DATASET
# but lives behind the very path it would resolve. DELIBERATELY DUMB — it resolves a path and
# nothing else (no hashes, no row counts); verification remains _preflight's job and still runs as
# the first statement of main(). Duplicated verbatim in kernel_r3.py because, by construction,
# neither kernel can import the other before this has run.
PAYLOAD_SLUG = "rtlforge-sft-r2e"   # dataset slug, from sft/kaggle/dataset-metadata.json
MANIFEST_NAME = "payload_manifest.json"   # a root is valid only if THIS sits directly under it


def _list_input_tree(root, maxdepth=3):
    """`root` walked to maxdepth as printable lines, so a 0-match bootstrap diagnoses itself."""
    if not os.path.isdir(root):
        return f"{root} MISSING"
    out = []
    for dp, dns, fns in os.walk(root):
        rel = os.path.relpath(dp, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        out.append(f"{'  ' * depth}{os.path.basename(dp) or dp}/ files={sorted(fns)}")
        dns.sort()
        if depth >= maxdepth:
            dns[:] = []
    return "\n".join(out)


def _bootstrap_payload(input_root="/kaggle/input"):
    if importlib.util.find_spec("sft") is not None:
        return None       # already importable (repo checkout, or bootstrapped) — nothing to do
    # The payload mounts NESTED at {input_root}/datasets/<owner>/<slug>, not the shallow
    # {input_root}/<slug> the old glob assumed (R3-2h). Accept both, nested first so it wins; a
    # candidate counts only if payload_manifest.json sits DIRECTLY under it (a slug-shaped dir with
    # no payload must NOT satisfy the glob), and realpath-dedup so one mount seen twice is one root.
    cands = (glob.glob(os.path.join(input_root, "datasets", "*", PAYLOAD_SLUG))
             + glob.glob(os.path.join(input_root, PAYLOAD_SLUG)))
    valid, seen = [], set()
    for p in cands:
        rp = os.path.realpath(p)
        if os.path.isfile(os.path.join(p, MANIFEST_NAME)) and rp not in seen:
            seen.add(rp)
            valid.append(p)
    if not valid:
        raise RuntimeError(
            f"[bootstrap] payload root not found for slug={PAYLOAD_SLUG} (no dir with "
            f"{MANIFEST_NAME}). {input_root} to depth 3:\n{_list_input_tree(input_root)}")
    if len(valid) > 1:
        raise RuntimeError(
            f"[bootstrap] >1 distinct payload root for slug={PAYLOAD_SLUG}: {valid} — attach "
            "exactly one current dataset version (sft/kaggle/R3_RUN.md).")
    print(f"[bootstrap] payload root={valid[0]}", flush=True)
    sys.path.insert(0, valid[0])
    return valid[0]


_bootstrap_payload()

from sft.kaggle.kernel_r2f import (  # noqa: E402
    WORKING, _dump_pip_freeze, _hw_check, _pip_install_lock, _preflight,
)
from sft.kaggle.kernel_r3 import (  # noqa: E402
    BASE_MODEL, PROBE_CANDIDATES, PROGRESS_EVERY, _budget_or_abort, _load_base, _render,
    assert_arm_load_config,
)
from sft.preds_schema import SMOKE_FIELD  # noqa: E402
from sft.r3_config import (  # noqa: E402  — THE single source (R3-2q-a); re-exported below
    GEN_MAX_NEW_TOKENS, LEG_A_SPLITS, LEG_B_SPLITS, R3_ARM_LEG, R3_ARM_LOAD_CONFIG, R3_EVAL_DECODE,
)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# SMOKE and SCREEN_N are resolved ABOVE, next to the mode banner (R3-2q-b).
# LEG=A|B runs ONE leg against a pre-existing artifact (resume: _done_keys skips what is on disk);
# unset runs both. A Leg-B-only rerun after leg A landed costs ~155 completions, not 352 (R3-2j).
LEG = (os.environ.get("LEG", "") or "").strip().upper() or None
# R3-2o DETERMINISM SCREEN. SCREEN_N>0 regenerates the FIRST N public tasks under the LEG-A load
# config (R3_ARM_LOAD_CONFIG) into a SEPARATE artifact — the screen asks whether the 4-BIT path is
# bit-reproducible, which R3-2n left UNMEASURED (only fp16 was shown nondeterministic). It is a
# screen, NOT a measurement: it never shares a path with OUT_NAME. Each replicate is a SEPARATE
# Kaggle session (fresh /kaggle/working); a second screen in the SAME session is refused below,
# because _done_keys would skip every row and hand back the FIRST run's file unchanged — which
# would read as a perfect 30/30 identity and select the wrong protocol.
# (the SCREEN_N env override itself is applied above, with the mode banner — R3-2q-b)
# After a leg frees its model, this much still-allocated VRAM (GiB) means the next leg's load may
# OOM — logged as a WARNING, not a hard fail (the eventual OOM message is more useful than a retry).
VRAM_CLEAR_GIB = 2.0

OUT_NAME = "r3_baseline_preds.jsonl"
SMOKE_OUT_NAME = "r3_baseline_preds.SMOKE.jsonl"   # NEVER the real artifact's path (R3-2f)
SCREEN_OUT_NAME = "r3_screen_preds.jsonl"          # R3-2o screen; NEVER OUT_NAME
ARM_OUT_NAME = "r3_arm_preds.jsonl"                # R3-2t arm;    NEVER OUT_NAME
ARM_ENV_NAME = "r3_arm_env.json"
ARM_BANNER_NAME = "r3_arm_banner.txt"              # the mode banner as a FILE, not only a log line
META_NAME = "r3_baseline_meta.json"

# LEG A = the arm's load config (4-bit NF4) — the REQUIRED artifact, the verdict's new referent.
# Sourced from kernel_r3.R3_ARM_LOAD_CONFIG (the single committed source, R3-2l) so the baseline
# referent and the R3-3 arm read ONE dict by construction, never two copies that could diverge.
LEG_A = {"leg": "A_4bit_nf4", "load_config": dict(R3_ARM_LOAD_CONFIG)}
# LEG B = R1c's original load config (float16 unquantized) — the reproducibility check. It MUST
# equal grade_r2f.R1C_LOAD_CONFIG exactly (that is what makes B a reproduction of R1c, not a new
# arm): device_map="auto" so the unquantized 7B shards across BOTH T4s — it does NOT fit one, and
# the first real run OOMed trying to place 13.36 GiB on a single 14.56 GiB T4 (R3-2j). R1c loaded
# fp16 the same way (sft/kaggle_sample.py:37, device_map="auto"). _load_base honors this string.
LEG_B = {"leg": "B_float16_unquantized", "load_config": {
    "dtype": "float16", "load_in_4bit": False, "quant_type": None, "double_quant": False,
    "compute_dtype": "float16", "device_map": "auto", "revision": None}}
# LEG ARM (R3-2t) = the R3 arm. SAME load config dict as Leg A (the single committed source), SAME
# frozen greedy decode, SAME 197 tasks in the SAME order — only the leg LABEL and the output path
# differ. Deliberate: anything else that moved would be a second confound on top of the arm (D39).
LEG_ARM = {"leg": R3_ARM_LEG, "load_config": dict(R3_ARM_LOAD_CONFIG)}

# LEG_A_SPLITS / LEG_B_SPLITS are imported from sft.r3_config (R3-2q-a) and re-exported above, so
# the OFFLINE screen verifier can resolve "which file is the public split" without importing this
# kernel. Leg A still covers all three splits and still runs FIRST (see main()).

# ---- RUN PROVENANCE (R3-2q-a) -----------------------------------------------------------------
# R3-2p's screen rows carried NOTHING that could distinguish one execution from another: id, split,
# completion, leg, load_config — all reproducible by `cp`. A 30/30 byte-identity therefore could not
# be told apart from a copied file, and the run's library versions were never recorded at all. Every
# emitted row now carries a per-session run_id + start time + the script that wrote it, and the
# screen path writes a versions block. That is what makes INDEPENDENCE provable next time.
RUN_STAMP: dict = {}
# What the model ACTUALLY reported at load, plus the revision it resolved to — captured in _run_leg
# (the only place holding the model) so the provenance block can name a measured revision rather
# than a reconstructed one.
LAST_LOAD: dict = {}
# The provenance keys a screen MUST carry. Partial provenance is refused, not padded.
SCREEN_ENV_KEYS = ("torch", "transformers", "accelerate", "bitsandbytes", "tokenizers", "cuda",
                   "model_revision", "kaggle_kernel_slug", "run_started_utc", "screen_n",
                   "kernel_script")
SCREEN_ENV_NAME = "r3_screen_env.json"


def _run_stamp() -> dict:
    """This session's identity — the SAME run_id the mode banner printed (R3-2q-b), so the log line
    on the Kaggle page and the copied-back rows name one run."""
    if not RUN_STAMP:
        RUN_STAMP.update(run_id=RUN_ID, run_started_utc=RUN_STARTED_UTC,
                         kernel_script=KERNEL_SCRIPT)
    return RUN_STAMP


def _screen_env(screen_n: int) -> dict:
    """The 11-key provenance block for a screen run. HARD FAILS if any key cannot be RESOLVED —
    a partial block would invite exactly the reconstruction (copying versions off another run or
    off the host) that makes provenance inference rather than measurement."""
    from importlib.metadata import PackageNotFoundError, version

    import torch

    def _pkg(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    stamp = _run_stamp()
    env = {"torch": _pkg("torch"), "transformers": _pkg("transformers"),
           "accelerate": _pkg("accelerate"), "bitsandbytes": _pkg("bitsandbytes"),
           "tokenizers": _pkg("tokenizers"), "cuda": torch.version.cuda,
           "model_revision": LAST_LOAD.get("model_revision"),
           "kaggle_kernel_slug": KERNEL_SLUG, "run_started_utc": stamp["run_started_utc"],
           "screen_n": screen_n, "kernel_script": KERNEL_SCRIPT,
           "run_id": stamp["run_id"]}          # ties the block to the rows it describes
    missing = sorted(k for k in SCREEN_ENV_KEYS if env.get(k) in (None, ""))
    if missing:
        raise SystemExit(
            f"SCREEN PROVENANCE UNRESOLVED for {missing} — refusing to emit a PARTIAL provenance "
            "block. A screen whose stack cannot be named cannot certify a determinism verdict, and "
            "reconstructing the values from another run is inference, not measurement. Fix the "
            "environment (or the resolution above) and rerun the screen.")
    return env


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _done_keys(out_path):
    """(leg, split, id) already written — resume support after a killed session."""
    done = set()
    if not os.path.exists(out_path):
        return done
    with open(out_path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue          # trailing partial line from a kill — regenerated below
            done.add((r["leg"], r["split"], r["id"]))
    return done


def _greedy(model, tok, prompt):
    """The FROZEN R1c decode: greedy (do_sample=False), max_new_tokens=1024. Do not add knobs."""
    import torch
    enc = tok(_render(tok, prompt), return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=R3_EVAL_DECODE["do_sample"],
                             max_new_tokens=GEN_MAX_NEW_TOKENS, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)


def _run_leg(leg, dataset, out_path, splits, *, limit=None, budget_total=None, smoke=False):
    """Generate one leg's completions, appending+flushing each row. Returns rows produced.
    `smoke` tags every row so a probe can never be graded as a measurement (R3-2f)."""
    # STRUCTURAL GUARD (R3-2q-b) — the WRITER refuses, not just the control flow above it. A screen
    # run that reached OUT_NAME would append 30 rows to the FROZEN Leg A referent artifact; that is
    # the worst failure available here, so it is made impossible at the only place rows are written
    # rather than left to an `if SCREEN_N: ... return` further up that a future edit could reorder.
    if SCREEN_N and os.path.basename(out_path) == OUT_NAME:
        raise SystemExit(
            f"REFUSING to write {OUT_NAME} on a SCREEN run (SCREEN_N={SCREEN_N}). The screen writes "
            f"{SCREEN_OUT_NAME}; {OUT_NAME} is the frozen Leg A referent and a screen must never "
            "touch it.")
    # Same guard for the ARM (R3-2t): appending 197 arm rows to the frozen referent would destroy
    # the baseline the arm is measured against — the worst outcome available on this path.
    if ARM and os.path.basename(out_path) == OUT_NAME:
        raise SystemExit(
            f"REFUSING to write {OUT_NAME} on an ARM run (ARM=1). The arm writes {ARM_OUT_NAME}; "
            f"{OUT_NAME} is the frozen Leg A referent and the arm must never touch it.")
    model, tok, load_cfg = _load_base(leg["load_config"])   # load_cfg = derived from the model
    # Capture what the model reported + the revision it resolved to, for the provenance block.
    # _commit_hash is transformers' record of the snapshot actually loaded; None here is not padded
    # over — _screen_env refuses to emit a partial block.
    LAST_LOAD.update(load_config=dict(load_cfg),
                     model_revision=getattr(getattr(model, "config", None), "_commit_hash", None))
    stamp = _run_stamp()
    done = _done_keys(out_path)
    tasks = []
    for fname, label in splits:
        for t in _read_jsonl(f"{dataset}/{fname}")[:limit]:
            tasks.append((label, t))
    total = budget_total or len(tasks)
    # SMOKE never produces PROBE_CANDIDATES (16) completions — it runs 2 prompts — so the full-run
    # threshold would leave the probe silent and the operator blind to the budget projection. In
    # SMOKE ONLY, fire the probe once the (tiny) task set is exhausted so the [budget] line prints;
    # `total` stays the full-run projection (197), so the number shown is the real full-run estimate
    # extrapolated from a handful of completions — high-variance, flagged as such below. The full
    # run keeps PROBE_CANDIDATES untouched (D37 pre-registration).
    probe_at = min(PROBE_CANDIDATES, len(tasks)) if smoke else PROBE_CANDIDATES
    t0 = time.monotonic()
    produced = 0
    probed = False
    with open(out_path, "a", encoding="utf-8") as f:
        for i, (label, task) in enumerate(tasks, 1):
            if (leg["leg"], label, task["id"]) in done:
                continue
            text = _greedy(model, tok, task["prompt"])
            row = {"id": task["id"], "split": label, "completion": text,
                   "leg": leg["leg"], "load_config": load_cfg,   # DERIVED, not the requested dict
                   **stamp}                                      # run_id / run_started_utc / script
            if smoke:
                row[SMOKE_FIELD] = True
            f.write(json.dumps(row) + "\n")
            f.flush()
            produced += 1
            if not probed and produced >= probe_at:
                if smoke:
                    print(f"[budget] SMOKE projection from n={produced} completions "
                          f"(full run probes at {PROBE_CANDIDATES}) — HIGH-VARIANCE, indicative "
                          "only, not a budget guarantee:", flush=True)
                _budget_or_abort(time.monotonic() - t0, produced, total)
                probed = True
            if i % PROGRESS_EVERY == 0:
                el = time.monotonic() - t0
                eta = (el / produced) * (len(tasks) - i) if produced else 0.0
                print(f"[gen] {i}/{len(tasks)} prompts elapsed={el:.0f}s eta={eta:.0f}s", flush=True)
    # REALIZED throughput at leg end — the number PROBE_SAFETY_FACTOR is re-checked against (R3-2j).
    if produced:
        realized = (time.monotonic() - t0) / produced
        print(f"[realized] leg {leg['leg']}: {realized:.1f}s/cand over {produced} completions",
              flush=True)
    # Free the GPU before the NEXT leg loads: leg B (fp16) OOMed with leg A's 4-bit weights still
    # resident (3.67 GiB "in use by this process"). del + gc + empty_cache, then report what remains.
    import gc
    import torch
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    alloc = torch.cuda.memory_allocated() / 2**30
    print(f"[vram] after leg {leg['leg']}: alloc={alloc:.2f}GiB", flush=True)
    if alloc > VRAM_CLEAR_GIB:
        print(f"[vram] WARNING: {alloc:.2f}GiB still allocated after leg {leg['leg']} "
              f"(> {VRAM_CLEAR_GIB:.1f}GiB) — the next leg's load may OOM", flush=True)
    return produced


def main():
    print(MODE_BANNER, flush=True)   # re-stated here; also the FIRST line of the run (module top)
    # SMOKE returns before the screen would run, so the pair would silently hand back a 2-row smoke
    # probe labelled as a 30-row screen. Refuse it instead (same dialect as --dry-run + PUSH=1).
    if SMOKE and SCREEN_N:
        raise SystemExit("SMOKE=1 and SCREEN_N>0 are contradictory: SMOKE writes a 2-row probe and "
                         "returns, so the screen would never run. Pick one.")
    # R3-2t: same dialect for the arm. Each of these returns early, so any pair would silently hand
    # back the FIRST path's artifact under the SECOND path's name — refuse instead.
    if ARM and (SMOKE or SCREEN_N):
        raise SystemExit(f"ARM=1 is contradictory with SMOKE={int(SMOKE)} / SCREEN_N={SCREEN_N}: "
                         "each writes its own artifact and returns. Pick exactly one path.")
    # R3-2q-a: HOISTED above the SMOKE/SCREEN branches. It used to sit AFTER the screen's early
    # return, so a mis-set LEG was silently ignored on the screen path — a config invariant the
    # baseline rows were validated against and the screen rows were not. Every path is checked now.
    if LEG not in (None, "A", "B"):
        raise SystemExit(f"bad LEG={LEG!r}: expected A, B, or unset (both)")
    # hash-pinned payload BEFORE any pip/network/torch; PINNED_MANIFEST_SHA (written into this
    # kernel at push time) makes a stale-dataset/kernel pairing a loud abort, not a silent run.
    DATASET, _pf = _preflight(pinned_manifest_sha=PINNED_MANIFEST_SHA)
    _hw_check()
    _pip_install_lock(DATASET)
    print("[pip] lock install done", flush=True)

    import torch
    sys.path.insert(0, DATASET)
    assert torch.cuda.is_available(), "no CUDA — Kaggle GPU accelerator not enabled"
    os.makedirs(WORKING, exist_ok=True)

    if SMOKE:
        # SMOKE output NEVER shares a path with the real artifact and every row is tagged
        # smoke=true, so a 2-row probe cannot be graded as the 197-row measurement (R3-2f).
        smoke_path = f"{WORKING}/{SMOKE_OUT_NAME}"
        n = _run_leg(LEG_A, DATASET, smoke_path, (("public.jsonl", "public"),), limit=2,
                     budget_total=197, smoke=True)
        print(f"R3-2d SMOKE done: {n} baseline completions (leg A, 2 public prompts) "
              f"-> {SMOKE_OUT_NAME} (tagged {SMOKE_FIELD}=true; NOT gradeable)")
        _dump_pip_freeze()
        return

    if SCREEN_N:
        # R3-2o: the 4-bit determinism screen. Leg-A load config, public split, first SCREEN_N
        # tasks (the same order leg A generated them in, so ids line up with the stored rows).
        # Grading + the sha compare run OFFLINE (sft.eval.r3_p1_protocol --screen).
        screen_path = f"{WORKING}/{SCREEN_OUT_NAME}"
        if os.path.exists(screen_path):
            raise SystemExit(
                f"{SCREEN_OUT_NAME} already exists — a replicate must be a FRESH file. _done_keys "
                "would skip every row and hand back the PREVIOUS run unchanged, which reads as a "
                "perfect 30/30 identity and selects the wrong protocol. Delete/rename it first.")
        n = _run_leg(LEG_A, DATASET, screen_path, (("public.jsonl", "public"),),
                     limit=SCREEN_N, budget_total=SCREEN_N)
        # The kwarg rename torch_dtype -> dtype must not have moved the load (D39/D56).
        assert_arm_load_config(LAST_LOAD["load_config"])
        # PROVENANCE — stdout AND a file. R3-2o's early return skipped the only artifact this path
        # wrote besides the rows, and the rows themselves named no stack, so the R3-2p screen could
        # not be certified at all. Both channels, because a copied-back file is what the operator
        # actually ships and the log is what survives when they forget.
        env = _screen_env(SCREEN_N)
        print("[screen_env] " + json.dumps(env, sort_keys=True), flush=True)
        pathlib.Path(f"{WORKING}/{SCREEN_ENV_NAME}").write_text(
            json.dumps(env, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"R3-2o SCREEN done: {n} leg-A completions on the first {SCREEN_N} public tasks "
              f"-> {SCREEN_OUT_NAME} (determinism screen; NOT the 197-row measurement); "
              f"provenance -> {SCREEN_ENV_NAME}")
        _dump_pip_freeze()
        return

    if ARM:
        # R3-2t THE ARM. The SAME frozen generation path as Leg A — _run_leg over LEG_A_SPLITS —
        # so the arm reproduces Leg A's id set AND emission order (held 12 -> public 155 ->
        # probe 30) by construction rather than by a re-derived list. Rows carry the per-run stamp
        # _run_leg already applies. Contract: docs/specs/r3_arm_artifact_spec_v1.md.
        arm_path = f"{WORKING}/{ARM_OUT_NAME}"
        if os.path.exists(arm_path):
            raise SystemExit(
                f"{ARM_OUT_NAME} already exists — an arm run must be a FRESH file. _done_keys would "
                "skip every row and hand back the PREVIOUS run unchanged, which would be graded as "
                "a new measurement. Delete/rename it first.")
        n_tasks = sum(len(_read_jsonl(f"{DATASET}/{fname}")) for fname, _ in LEG_A_SPLITS)
        n = _run_leg(LEG_ARM, DATASET, arm_path, LEG_A_SPLITS, budget_total=n_tasks)
        # The load actually performed still IS the arm's NF4 block (D39/D56) — model self-report.
        assert_arm_load_config(LAST_LOAD["load_config"])
        # PROVENANCE, all three out-of-file legs the contract requires (§3, §8): the 11 measured
        # env keys + run_id, the mode banner, and this session's pip freeze. Both channels — the
        # log is what survives when the operator forgets to copy back, the file is what they ship.
        env = _screen_env(n_tasks)
        print("[arm_env] " + json.dumps(env, sort_keys=True), flush=True)
        pathlib.Path(f"{WORKING}/{ARM_ENV_NAME}").write_text(
            json.dumps(env, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        pathlib.Path(f"{WORKING}/{ARM_BANNER_NAME}").write_text(MODE_BANNER + "\n",
                                                                encoding="utf-8")
        print(f"R3-2t ARM done: {n} completions over {n_tasks} leg-A tasks -> {ARM_OUT_NAME}; "
              f"provenance -> {ARM_ENV_NAME}, banner -> {ARM_BANNER_NAME}")
        _dump_pip_freeze()
        return

    out_path = f"{WORKING}/{OUT_NAME}"

    # LEG A FIRST and COMPLETE — the required artifact must exist before Leg B risks the clock.
    # _done_keys skips rows already on disk, so a re-run resumes; LEG=B skips loading A's model
    # entirely for a ~155-completion Leg-B-only rerun against an existing artifact (R3-2j).
    a = b = None
    if LEG in (None, "A"):
        a = _run_leg(LEG_A, DATASET, out_path, LEG_A_SPLITS, budget_total=197)
        print(f"[leg A] 4-bit NF4 complete: {a} rows (held+public+probe) -> {OUT_NAME}", flush=True)
    if LEG in (None, "B"):
        b = _run_leg(LEG_B, DATASET, out_path, LEG_B_SPLITS, budget_total=155)
        print(f"[leg B] float16 unquantized (device_map=auto, both T4s) complete: {b} rows (public) "
              f"-> {OUT_NAME}", flush=True)

    pathlib.Path(f"{WORKING}/{META_NAME}").write_text(json.dumps({
        "unit": KERNEL_UNIT, "script": "kernel_r3_baseline.py", "base_model": BASE_MODEL,
        "eval_decode": R3_EVAL_DECODE, "legs": [LEG_A, LEG_B], "leg_filter": LEG,
        "n_rows": {"A_4bit_nf4": a, "B_float16_unquantized": b},
        "no_training": True, "adapter": None,
        "note": "EVAL ONLY. Decode is byte-identical to R1c; the legs differ in load config — leg B "
                "adds device_map=auto (both T4s) because unquantized fp16 does not fit one. Grading "
                "+ the load-config parity assertion run offline (sft.eval.grade_r2f).",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _dump_pip_freeze()
    print(f"R3-2d kernel done: {OUT_NAME} (leg A {a} rows, leg B {b} rows), no training")


if __name__ == "__main__":
    main()
