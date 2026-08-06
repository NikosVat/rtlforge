"""Kaggle dual-T4 entrypoint for RTLForge R3-2 CANDIDATE GENERATION (sampled). Human-triggered.

NO TRAINING, NO ADAPTER, NO EVAL. This kernel writes the SAMPLED candidate artifact that R3-3's
preference-pair builder consumes. Contract: docs/specs/r3_cand_contract.md (pre-registered, D66).

WHAT THIS IS NOT (contract section 0, verbatim in force): this artifact is NOT evaluated by P1-P4, is
NOT compared to the referent, and produces no R3 number. It is an input to R3-3. The eval splits are
never read here. base@4bit stays EXACT & FINAL.

WHY A THIRD KERNEL. kernel_r3_baseline's ARM path is `_run_leg` over LEG_A_SPLITS under the FROZEN
GREEDY decode with `adapter: None` — a base re-execution (D68), which is why R3-2u's P1 compared base
to itself. kernel_r3.py samples k=8 but its rows carry no run_id, no path, no source join, no
per-row load_config, and it writes no env block, no banner and no engagement check, so its output
cannot satisfy the contract. Neither is modified: kernel_r3_baseline is FROZEN by this unit's
constraints, and kernel_r3 is a payload file with a pinned sha whose R3-1 consumers already read it.

REUSED VERBATIM, never forked:
  kernel_r2f._preflight / _hw_check / _pip_install_lock / _dump_pip_freeze   (hash-pinned payload)
  kernel_r3._load_base / assert_arm_load_config / _render / _budget_or_abort / _candidate_seed
  cand_rows.cand_row / serialize / banner / engagement                       (torch-free, shared
      with scripts/r3_cand_ingest.py so writer and reader cannot drift)

DETERMINISM IS NOT CLAIMED (contract section 5). Sampled decode is not byte-reproducible across
runs; re-run identity is neither required nor gated. Provenance is per-row run_id + the MEASURED env
block + the banner + this session's pip freeze, and the pip freeze is CONTRACTUAL — the R3-2p screen
wrote one and never copied it back, so the repo holds none for the screen. That is not repeated.
"""
# ---- RUN MODE (line rewritten by build_and_push.sh — do not reformat) ----
SMOKE = False   # SMOKE_FLAG_LINE
CAND = False   # CAND_FLAG_LINE
SHARD = ""   # SHARD_FLAG_LINE
PINNED_MANIFEST_SHA = ""   # PINNED_MANIFEST_SHA_LINE
import datetime  # noqa: E402
import glob  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402

KERNEL_SCRIPT = "kernel_r3_cand.py"
KERNEL_UNIT = "R3-2v"
KERNEL_IDENTITY = f"[kernel] unit={KERNEL_UNIT} script=kernel_r3_cand.py"
# The kernel slug build_and_push.sh DERIVES from (KERNEL_UNIT, script stem) — recomputed here by the
# same rule so a run can NAME the Kaggle page it ran on without a push-time rewrite (R3-2q-a).
KERNEL_SLUG = re.sub(r"[^a-z0-9]+", "-",
                     f"rtlforge-{KERNEL_UNIT}-{KERNEL_SCRIPT[len('kernel_'):-3]}".lower()).strip("-")
# ---- RUN MODE, RESOLVED --------------------------------------------------------------------
# BAKED by build_and_push.sh and env-overridable locally, exactly like SMOKE/ARM: a Kaggle session
# inherits no operator environment, so an env-only flag would silently never arrive (R3-2q-b).
SMOKE = os.environ.get("SMOKE", "1" if SMOKE else "0") not in ("", "0", "false", "False")
CAND = os.environ.get("CAND", "1" if CAND else "0") not in ("", "0", "false", "False")
# SHARD="i/N" restricts THIS session to a CONTIGUOUS range of the pinned selection order (D76).
# BAKED exactly like CAND for exactly the same reason: a Kaggle session inherits no operator
# environment, so kernel_r3's env-only SHARD would silently never arrive (the R3-2q-b lesson).
# Empty => the whole 82-problem selection in one session, i.e. the unsharded R3-2v behaviour.
SHARD = ((os.environ.get("SHARD", "") or SHARD) or "").strip() or None
# ONE run identity per session: the banner's run_id is the SAME uuid stamped onto every emitted row.
RUN_ID = str(uuid.uuid4())
RUN_STARTED_UTC = (datetime.datetime.now(datetime.timezone.utc)
                   .replace(microsecond=0).isoformat().replace("+00:00", "Z"))
RUN_PATH = "smoke" if SMOKE else "cand"
# Same banner SHAPE the arm and screen use, so one reader parses all three (cand_rows.banner builds
# the identical string; main() asserts they agree once cand_rows is importable — the banner has to be
# printable BEFORE the bootstrap, which is why it is composed here rather than imported).
MODE_BANNER = (f"[mode] SCREEN_N=0 path={RUN_PATH} kernel_script={KERNEL_SCRIPT} "
               f"run_id={RUN_ID}")

# FIRST EXECUTABLE STATEMENTS — ahead of the bootstrap and every sft import, so even an import-time
# crash is attributable to a NAMED kernel (R3-2f). __main__-guarded so IMPORTING this module is
# silent (an offline verifier that imported a kernel used to emit a spurious second banner).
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

from sft.kaggle import cand_rows as CR  # noqa: E402  — row shape + engagement, shared with ingest
from sft.kaggle.kernel_r2f import (  # noqa: E402
    WORKING, _dump_pip_freeze, _hw_check, _pip_install_lock, _preflight,
)
from sft.kaggle.kernel_r3 import (  # noqa: E402
    K, PROBE_CANDIDATES, PROGRESS_EVERY, R3_SAMPLING_DECODE, _budget_or_abort,
    _candidate_seed, _load_base, _parse_shard, _render, assert_arm_load_config,
)
from sft.preds_schema import SMOKE_FIELD  # noqa: E402
from sft.r3_config import GEN_MAX_NEW_TOKENS  # noqa: E402

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

POOL_NAME = "r3_prompt_pool.jsonl"
SELECTED_NAME = "r3_cand_selected_ids.json"        # sha-pinned selection (scripts/r3_cand_budget.py)
OUT_NAME = "r3_cand_preds.jsonl"
SMOKE_OUT_NAME = "r3_cand_preds.SMOKE.jsonl"       # NEVER the real artifact's path (R3-2f)
ENV_NAME = "r3_cand_env.json"
BANNER_NAME = "r3_cand_banner.txt"

# What the model ACTUALLY reported at load, plus the revision it resolved to — captured where the
# model is held so the provenance block names a MEASURED revision, never a reconstructed one.
LAST_LOAD: dict = {}


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _cand_env(n_rows: int) -> dict:
    """The 12-key provenance block (contract section 6). HARD FAILS if any key cannot be RESOLVED —
    a partial block invites exactly the reconstruction (copying versions off another run or off the
    host) that makes provenance inference rather than measurement."""
    from importlib.metadata import PackageNotFoundError, version

    import torch

    def _pkg(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    env = {"torch": _pkg("torch"), "transformers": _pkg("transformers"),
           "accelerate": _pkg("accelerate"), "bitsandbytes": _pkg("bitsandbytes"),
           "tokenizers": _pkg("tokenizers"), "cuda": torch.version.cuda,
           "model_revision": LAST_LOAD.get("model_revision"),
           "kaggle_kernel_slug": KERNEL_SLUG, "run_started_utc": RUN_STARTED_UTC,
           "screen_n": n_rows, "kernel_script": KERNEL_SCRIPT,
           "run_id": RUN_ID}                       # ties the block to the rows it describes
    missing = sorted(k for k in CR.CAND_ENV_KEYS if env.get(k) in (None, ""))
    if missing:
        raise SystemExit(
            f"CAND PROVENANCE UNRESOLVED for {missing} — refusing to emit a PARTIAL provenance "
            "block. A run whose stack cannot be named cannot support any downstream claim, and "
            "reconstructing the values from another run is inference, not measurement.")
    return env


def _sfx(name: str, sfx: str) -> str:
    """`r3_cand_preds.jsonl` + `.shard0` -> `r3_cand_preds.shard0.jsonl`. Empty sfx is identity, so
    the unsharded run keeps the exact contract section 1 filenames."""
    stem, dot, ext = name.rpartition(".")
    return f"{stem}{sfx}{dot}{ext}"


def _shard_work(work, shard):
    """CONTIGUOUS slice of the PINNED selection order, plus the artifact-name suffix.

    NOT kernel_r3._shard_pool. That one strides `k % N` over LEXICOGRAPHICALLY sorted prompt_ids,
    which INTERLEAVES the shards and re-sorts away the pinned order. Here the boundary falls on
    PROBLEM boundaries — a problem's k=8 completions never split across sessions (D76), because
    preference pairs are built WITHIN a problem and a straddled problem would make every pair from
    it a cross-environment comparison. The arithmetic is the same as
    scripts/r3_shard_plan.shard_bounds (asserted in tests/test_r3_shard_and_merge.py) so the plan
    the operator reads and the slice the kernel takes cannot diverge."""
    if shard is None:
        return list(work), ""
    i, n = shard
    return work[i * len(work) // n:(i + 1) * len(work) // n], f".shard{i}"


def _resolve_work(dataset):
    """The selected problems, in the SELECTION's order, joined to the pool. Every selected id must
    resolve — a silently short work list would produce a row count the ingest rejects, but only
    after a whole GPU session had been spent."""
    pool = {p["task_id"]: p for p in _read_jsonl(f"{dataset}/{POOL_NAME}")}
    sel = json.loads(pathlib.Path(f"{dataset}/{SELECTED_NAME}").read_text(encoding="utf-8"))
    missing = [i for i in sel["ids"] if i not in pool]
    if missing:
        raise SystemExit(
            f"SELECTION/POOL MISMATCH: {len(missing)} selected id(s) absent from {POOL_NAME}, "
            f"first {missing[:5]}. The payload's pool and selection disagree — re-freeze the "
            "payload (python sft/kaggle/payload.py freeze) and re-push; do NOT generate a partial "
            "candidate set.")
    if len(sel["ids"]) != sel["n_selected"]:
        raise SystemExit(f"{SELECTED_NAME}: n_selected={sel['n_selected']} but {len(sel['ids'])} "
                         "ids listed — refusing to run against a selection that miscounts itself.")
    return [pool[i] for i in sel["ids"]], sel


def _generate(model, tok, work, out_path, load_cfg, *, smoke=False):
    """k=8 SAMPLED completions per problem, APPENDED + FLUSHED as produced (a killed session leaves
    valid partial JSONL). The RNG is re-seeded immediately before EACH sample from
    _candidate_seed(candidate_idx) — position-independent by construction (contract section 2)."""
    import torch
    total = len(work) * K
    t0 = time.monotonic()
    produced = 0
    probed = False
    probe_at = min(PROBE_CANDIDATES, total) if smoke else PROBE_CANDIDATES
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        for pi, p in enumerate(work, 1):
            enc = tok(_render(tok, p["prompt"]), return_tensors="pt").to(model.device)
            for idx in range(K):
                torch.manual_seed(_candidate_seed(idx))
                out = model.generate(
                    **enc, do_sample=R3_SAMPLING_DECODE["do_sample"],
                    temperature=R3_SAMPLING_DECODE["temperature"],
                    top_p=R3_SAMPLING_DECODE["top_p"], max_new_tokens=GEN_MAX_NEW_TOKENS,
                    pad_token_id=tok.eos_token_id)
                text = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
                row = CR.cand_row(prompt_id=p["task_id"], candidate_idx=idx, completion=text,
                                  source=p["source"], family=p.get("family", "unknown"),
                                  run_id=RUN_ID, load_config=load_cfg)
                if smoke:              # a probe must never validate as candidates (R3-2f)
                    row[SMOKE_FIELD] = True
                f.write(CR.serialize(row) + "\n")
                f.flush()
                produced += 1
                if not probed and produced >= probe_at:
                    _budget_or_abort(time.monotonic() - t0, produced, total)
                    probed = True
            if pi % PROGRESS_EVERY == 0:
                el = time.monotonic() - t0
                eta = (el / produced) * (total - produced) if produced else 0.0
                print(f"[gen] {pi}/{len(work)} problems ({produced}/{total} samples) "
                      f"elapsed={el:.0f}s eta={eta:.0f}s", flush=True)
    if produced:
        print(f"[realized] cand: {(time.monotonic() - t0) / produced:.1f}s/sample over {produced} "
              "completions", flush=True)
    return produced


def main():
    print(MODE_BANNER, flush=True)   # re-stated here; also the FIRST line of the run (module top)
    # The banner this run PRINTED and the banner cand_rows would BUILD must be one string, or the
    # ingest's `path=cand` + run_id tie is reading a format nothing else writes.
    if not SMOKE:   # the SMOKE path stamps path=smoke on purpose; cand_rows only builds path=cand
        assert MODE_BANNER == CR.banner(run_id=RUN_ID, n_rows=0, kernel_script=KERNEL_SCRIPT), \
            "MODE_BANNER drifted from cand_rows.banner — the banner format forked"
    if not (CAND or SMOKE):
        raise SystemExit(
            "CAND is False and SMOKE is False — this kernel has no other path. Push with "
            "`CAND=1 PUSH=1 bash sft/kaggle/build_and_push.sh`, which BAKES the flag "
            "(CAND_FLAG_LINE); an env-only flag never reaches a Kaggle session.")

    DATASET, _pf = _preflight(pinned_manifest_sha=PINNED_MANIFEST_SHA)
    _hw_check()
    _pip_install_lock(DATASET)
    print("[pip] lock install done", flush=True)

    import torch
    sys.path.insert(0, DATASET)
    assert torch.cuda.is_available(), "no CUDA — Kaggle GPU accelerator not enabled"
    os.makedirs(WORKING, exist_ok=True)

    work, sel = _resolve_work(DATASET)
    n_selected = len(work)
    shard = _parse_shard(SHARD)
    work, sfx = _shard_work(work, shard)
    if SMOKE:
        work = work[:2]
    out_path = f"{WORKING}/{SMOKE_OUT_NAME if SMOKE else _sfx(OUT_NAME, sfx)}"
    if os.path.exists(out_path):
        raise SystemExit(
            f"{os.path.basename(out_path)} already exists — a candidate run must be a FRESH file. "
            "Appending would mix two run_ids into one artifact, which the ingest rejects on check 5 "
            "after the session is already spent. Delete/rename it first.")
    lo = 0 if shard is None else shard[0] * n_selected // shard[1]
    print(f"[shard] SHARD={SHARD} -> pool[{lo}:{lo + len(work)}] of {n_selected}, suffix "
          f"{sfx or '(none)'} — problem-aligned, pinned order preserved (D76)", flush=True)
    print(f"[select] {len(work)} problems x k={K} = {len(work) * K} samples "
          f"(selection_seed={sel['selection_seed']}, pool_sha256={sel['pool_sha256'][:12]}..)",
          flush=True)

    model, tok, load_cfg = _load_base()            # load_cfg = what the model ACTUALLY reported
    LAST_LOAD.update(load_config=dict(load_cfg),
                     model_revision=getattr(getattr(model, "config", None), "_commit_hash", None))
    # The load actually performed still IS the arm's NF4 / double_quant=False block (D39/D56).
    assert_arm_load_config(load_cfg)

    produced = _generate(model, tok, work, out_path, load_cfg, smoke=SMOKE)

    rows = _read_jsonl(out_path)
    eng = CR.engagement(rows)
    print("[engagement] " + json.dumps({k: v for k, v in eng.items()
                                        if k != "per_problem_distinct"}, sort_keys=True),
          flush=True)
    if not eng["ok"]:
        # REPORTED here, ENFORCED at ingest (contract section 7/9). The kernel says it loudly on the
        # run page so the operator learns it before spending a copy-back, but the artifact is still
        # written — a refused artifact is evidence, and deleting it would hide the failure mode.
        print("[engagement] " + CR.engagement_failure(eng), flush=True)

    if SMOKE:
        _dump_pip_freeze()
        print(f"R3-2v SMOKE done: {produced} sampled candidates (2 problems x k={K}) -> "
              f"{SMOKE_OUT_NAME} (tagged {SMOKE_FIELD}=true; NOT ingestable)")
        return

    # PROVENANCE, all three out-of-file legs (contract sections 1/6): the 12 measured env keys, the
    # banner, and this session's pip freeze. Both channels — the log survives when the operator
    # forgets to copy back, the file is what they ship.
    env = _cand_env(produced)
    print("[cand_env] " + json.dumps(env, sort_keys=True), flush=True)
    env_name, banner_name = _sfx(ENV_NAME, sfx), _sfx(BANNER_NAME, sfx)
    pathlib.Path(f"{WORKING}/{env_name}").write_text(
        json.dumps(env, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pathlib.Path(f"{WORKING}/{banner_name}").write_text(MODE_BANNER + "\n", encoding="utf-8")
    _dump_pip_freeze()
    # A SHARDED session's freeze is copied to a shard-named sibling so two sessions' downloads
    # cannot land on one filename. _dump_pip_freeze is a frozen payload helper and is not modified.
    freeze_name = _sfx("pip_freeze.txt", sfx)
    if sfx:
        shutil.copyfile(f"{WORKING}/pip_freeze.txt", f"{WORKING}/{freeze_name}")
    print(f"R3-2v CAND done: {produced} sampled candidates over {len(work)} problems -> "
          f"{os.path.basename(out_path)}; provenance -> {env_name}, banner -> {banner_name}, "
          f"freeze -> {freeze_name}. NO grading, NO verdict, no R3 number.")


if __name__ == "__main__":
    main()
