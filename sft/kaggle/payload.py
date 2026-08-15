"""Single source of truth for the R2f Kaggle payload.

The R2e bug: build_and_push.sh copied train.jsonl and the two R2f data files
(train_r2f.jsonl, r2f_probe.jsonl) were a manual `cp` afterthought outside the
script — so they never made the pushed dataset and the GPU run died 60s in.

Fix: payload_manifest.json (committed next to this file) is the ONE declaration of
what ships — every file, its FROZEN sha256, and the scalar row counts the kernel
asserts. Nothing is copied that is not in the manifest.

  freeze   recompute hashes + scalars from the repo, rewrite the committed manifest.
           Run once when the corpus/runtime legitimately changes, then commit.
  build    verify every repo file against the manifest's frozen hash, then assemble
           the payload dir (manifest ships inside it). HARD-FAILS on any missing file
           or hash drift — a hand-edited/stale corpus cannot be packaged.

Pure stdlib, no repo imports: runs from any cwd (`python sft/kaggle/payload.py ...`)
and the Kaggle-side preflight (sft/kaggle/kernel_r2f.py) reuses the same sha256/count
checks reimplemented stdlib-only against the shipped manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).resolve().parent / "payload_manifest.json"
REPORT = ROOT / "sft" / "data" / "train_r2f.report.json"

# The ONLY declaration of payload contents. (src relative to repo ROOT, dst in payload).
# Scalars are derived — data files are also asserted by row count on Kaggle.
FILES: list[tuple[str, str]] = [
    # data the kernel trains/evals/grades on
    ("sft/data/train_r2f.jsonl", "train_r2f.jsonl"),
    ("sft/data/r2f_probe.jsonl", "r2f_probe.jsonl"),
    ("eval/tasks/public.jsonl", "public.jsonl"),
    ("eval/tasks/held_out.jsonl", "held_out.jsonl"),
    # R3 candidate-sampling prompt pool (STEP 1) — kernel_r3 samples these AND uses their
    # references for the base-loss piggyback. Added to THE manifest (not a fork).
    ("sft/data/r3_prompt_pool.jsonl", "r3_prompt_pool.jsonl"),
    # R3-2v: the sha-pinned candidate SELECTION (scripts/r3_cand_budget.py). kernel_r3_cand reads
    # it from the payload — the pool cap is decided offline, before a session is spent, so the
    # kernel must never re-derive which problems to sample.
    ("sft/data/r3_cand_selected_ids.json", "r3_cand_selected_ids.json"),
    # R3-3f: the SEGMENT-2 selection (D94). Ships ALONGSIDE segment 1's, never instead of it — the
    # kernel's SELECTED_NAME picks which one it reads, and build_and_push.sh refuses to push a
    # SEGMENT whose ids artifact is absent from the assembled payload.
    ("sft/data/r3_pool_growth_01_selected_ids.json", "r3_pool_growth_01_selected_ids.json"),
    # R3-3p: what the PREFERENCE-TRAINING kernel executes and checks itself against. The contract is
    # the FROZEN recipe (D103) and kernel_r3_pref asserts its text sha off the PAYLOAD copy before
    # any weight loads; the pairs are the ADMITTED training input (183 over 67 — an INPUT, never an
    # R3 number); the referent preds ship because the LEG_A id list is READ off their `leg` rows,
    # exactly as scripts/r3_cand_overlap.eval_ids reads them — a hardcoded id list would be a second
    # declaration of the eval split that can drift from the artifact P1-P4 actually scores.
    ("docs/specs/r3_train_contract_01.json", "r3_train_contract_01.json"),
    # R3-3y: contract 02 is the address the RETARGETED kernel_r3_pref reads BY NAME (D119) —
    # read_contract opens r3_train_contract_02.json and asserts its text sha before any weight loads.
    # It ships ALONGSIDE contract 01, never instead of it: contract 01 stays the R3-3u positive
    # control and the R3-3r receipt's recorded refusal, both reproducible only from a payload the
    # kernel could load. The retarget moved the kernel but not the payload — R3-3x/D120 refused on
    # exactly this gap; this line closes it.
    ("docs/specs/r3_train_contract_02.json", "r3_train_contract_02.json"),
    ("sft/runs/r3_pairs/pairs.union_None_pool_growth_01.jsonl",
     "pairs.union_None_pool_growth_01.jsonl"),
    ("sft/data/r3_baseline_preds.jsonl", "r3_baseline_preds.jsonl"),
    # configs (hyperparameters + smoke)
    ("sft/configs/qlora_t4.yaml", "sft/configs/qlora_t4.yaml"),
    ("sft/configs/qlora_smoke.yaml", "sft/configs/qlora_smoke.yaml"),
    # the SFT stack pins
    ("sft/requirements-train.txt", "requirements-train.txt"),
    ("sft/requirements-train.lock.txt", "requirements-train.lock.txt"),
    # packaged sft/ + bake/ runtime trees (the kernel's import graph)
    ("sft/__init__.py", "sft/__init__.py"),
    ("sft/preds_schema.py", "sft/preds_schema.py"),
    # R3-2q-a: the shared run constants (arm load config, eval decode, leg splits). Both kernels
    # import it at module level, so it MUST ship or the Kaggle run dies on ModuleNotFoundError.
    ("sft/r3_config.py", "sft/r3_config.py"),
    ("sft/train_qlora.py", "sft/train_qlora.py"),
    # R3-2f: the sft.kaggle modules the PUSHED entrypoint imports at module level. Kaggle uploads
    # ONE code_file (there is no bundler), so kernel_r3_baseline's `from sft.kaggle.kernel_r2f
    # import ...` can only resolve if these ship — that import is what killed the R3-2d session.
    ("sft/kaggle/__init__.py", "sft/kaggle/__init__.py"),
    ("sft/kaggle/kernel_r2f.py", "sft/kaggle/kernel_r2f.py"),
    ("sft/kaggle/kernel_r3.py", "sft/kaggle/kernel_r3.py"),
    # R3-2v: kernel_r3_cand imports cand_rows at module level for the row shape + engagement check.
    ("sft/kaggle/cand_rows.py", "sft/kaggle/cand_rows.py"),
    ("bake/__init__.py", "bake/__init__.py"),
    ("bake/prompts.py", "bake/prompts.py"),
]

# scalar name -> payload dst whose non-empty line count it pins (asserted in preflight)
ROW_SCALARS = {
    "train_rows": "train_r2f.jsonl",
    "probe_rows": "r2f_probe.jsonl",
    "public_rows": "public.jsonl",
    "held_rows": "held_out.jsonl",
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def count_rows(path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for ln in f if ln.strip())


def _scalars() -> dict:
    # train_rows/probe_rows come from the corpus report (never hardcoded); the two
    # eval splits are counted directly.
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    c = rep["counts"]
    return {
        "train_rows": c["merged_total"],
        "probe_rows": c["probe"],
        "public_rows": count_rows(ROOT / "eval/tasks/public.jsonl"),
        "held_rows": count_rows(ROOT / "eval/tasks/held_out.jsonl"),
        "pool_rows": count_rows(ROOT / "sft/data/r3_prompt_pool.jsonl"),  # R3 sampling pool
    }


def freeze() -> dict:
    files = []
    for src, dst in FILES:
        p = ROOT / src
        if not p.exists():
            raise SystemExit(f"freeze: repo missing {src}")
        files.append({"src": src, "dst": dst, "sha256": sha256(p)})
    manifest = {"unit": "R2f+R3", "files": files, "scalars": _scalars()}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"froze {len(files)} files, scalars={manifest['scalars']}")
    return manifest


def build(out) -> Path:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for e in manifest["files"]:
        src = ROOT / e["src"]
        if not src.exists():
            raise SystemExit(f"build: repo missing {e['src']}")
        actual = sha256(src)
        if actual != e["sha256"]:
            raise SystemExit(
                f"build: hash drift {e['src']}: manifest={e['sha256'][:12]} "
                f"repo={actual[:12]} — re-freeze (python sft/kaggle/payload.py freeze) "
                "if the change is intended, then commit.")
        dst = out / e["dst"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    # ship the manifest itself (preflight verifies the payload against it)
    shutil.copyfile(MANIFEST, out / "payload_manifest.json")
    # kaggle needs dataset-metadata.json in the uploaded dir; slug varies per run so
    # it is NOT hash-pinned.
    meta = ROOT / "sft/kaggle/dataset-metadata.json"
    if meta.exists():
        shutil.copyfile(meta, out / "dataset-metadata.json")
    print(f"built payload -> {out} ({len(manifest['files'])} files, "
          f"scalars={manifest['scalars']})")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze", help="rewrite payload_manifest.json from the repo")
    b = sub.add_parser("build", help="assemble the hash-verified payload dir")
    b.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "freeze":
        freeze()
    elif args.cmd == "build":
        build(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
