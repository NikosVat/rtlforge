"""Pre-push guard for the R2e Kaggle SFT run — the human runs this immediately
before `PUSH=1 bash sft/kaggle/build_and_push.sh`.

    python sft/kaggle/preflight.py            # structural checks; placeholder slug = WARN
    python sft/kaggle/preflight.py --strict    # placeholder slug = hard FAIL (non-zero)

Structural checks (always required) guard against the schema drift that would
silently break the run: the training corpus, the kernel's preds contract, and
the Kaggle metadata/config cross-references.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# After the sys.path fix so a CLI run from any cwd resolves the import. bake.prompts
# is pure stdlib; grade_preds is reused for its eval-set accessor (no third-party deps).
from bake.prompts import extract_rtl, wrap_rtl  # noqa: E402
from sft import grade_preds, preds_schema  # noqa: E402

KDIR = ROOT / "sft" / "kaggle"
TRAIN = ROOT / "sft" / "data" / "train.jsonl"
KERNEL = KDIR / "kernel.py"
KERNEL_META = KDIR / "kernel-metadata.json"
DATASET_META = KDIR / "dataset-metadata.json"
CFG = ROOT / "sft" / "configs" / "qlora_t4.yaml"

_PLACEHOLDER_MARKERS = ("your", "username", "changeme", "placeholder", "todo",
                        "example", "owner", "<", "xxxx")


def _is_placeholder(slug: str) -> bool:
    s = slug.lower()
    return not s or any(m in s for m in _PLACEHOLDER_MARKERS)


def structural_checks() -> tuple[bool, list[str]]:
    """Return (all_ok, human-readable lines). Prints the train row count."""
    lines: list[str] = []
    ok = True

    def fail(msg: str) -> None:
        nonlocal ok
        ok = False
        lines.append("FAIL: " + msg)

    # --- train.jsonl ---
    if not TRAIN.exists():
        fail(f"{TRAIN} missing")
    else:
        rows, bad = [], False
        for i, line in enumerate(TRAIN.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                fail(f"train.jsonl line {i} invalid JSON: {e}")
                bad = True
                break
        if not bad:
            lines.append(f"train.jsonl: {len(rows)} rows")
            if not rows:
                fail("train.jsonl has no rows")
            for i, r in enumerate(rows, 1):
                if "prompt" not in r or "completion" not in r:
                    fail(f"train.jsonl row {i} missing prompt/completion")
                    break
                raw = r["completion"]
                rtl, abstained = extract_rtl(wrap_rtl(raw))
                if abstained or rtl != raw:
                    fail(f"train.jsonl row {i} completion is not verilog-fenceable "
                         "(wrap_rtl/extract_rtl parity round-trip failed)")
                    break
            else:
                if rows:
                    lines.append("OK: every row has prompt+completion and is verilog-fenceable")

            # --- ids: uniqueness, count sanity, contamination (never a WARN) ---
            # The corpus keys on task_id (the eval problem id namespace) with MANY
            # completions per problem by design, so per-row task_id is not unique;
            # the satisfiable "no accidental duplication" invariant is a unique
            # (task_id, completion) per row. Contamination joins train task_id ->
            # eval id, matching how grade_preds joins preds id -> eval id.
            if rows and all("task_id" in r for r in rows):
                task_ids = [r["task_id"] for r in rows]
                pairs = [(r["task_id"], r["completion"]) for r in rows]
                n = len(rows)
                lines.append(f"train_rows: {n}")
                if len(set(pairs)) != len(pairs):
                    dups = sorted({tid for tid, _ in pairs if pairs.count((tid, _)) > 1})
                    fail(f"train.jsonl has duplicate (task_id, completion) rows: {dups[:10]}")
                # Reuse grade_preds' eval-set accessor; sizes derived, never hardcoded.
                held_ids = set(grade_preds._tasks_by_id(
                    ROOT / grade_preds.SPLIT_FILES[preds_schema.HELD]))
                public_ids = set(grade_preds._tasks_by_id(
                    ROOT / grade_preds.SPLIT_FILES[preds_schema.PUBLIC]))
                if n in (len(held_ids), len(public_ids)):
                    fail(f"train row count {n} equals an eval-split size "
                         f"(held={len(held_ids)}, public={len(public_ids)}) — pointed at a split?")
                elif n < 200:
                    fail(f"train row count {n} below the 200 floor")
                else:
                    lines.append(f"OK: train_rows {n} is not an eval-split size and >= 200")
                overlap = set(task_ids) & (held_ids | public_ids)
                if overlap:
                    fail(f"CONTAMINATION: {len(overlap)} train task_id(s) also in eval splits: "
                         f"{sorted(overlap)[:20]}")
                else:
                    lines.append("contamination: none")
            elif rows:
                fail("train.jsonl rows missing task_id (cannot check contamination)")

    # --- kernel preds contract ---
    src = KERNEL.read_text(encoding="utf-8") if KERNEL.exists() else ""
    if not src:
        fail("kernel.py missing")
    else:
        if "SMOKE" in src:
            lines.append("OK: kernel has a SMOKE branch")
        else:
            fail("kernel.py has no SMOKE branch")
        if "preds.jsonl" in src and "write_all_preds" in src:
            lines.append("OK: kernel writes preds.jsonl on both splits (write_all_preds)")
        else:
            fail("kernel.py does not write preds.jsonl on both splits")

    # --- metadata / dataset / config cross-references ---
    try:
        km = json.loads(KERNEL_META.read_text(encoding="utf-8"))
        dm = json.loads(DATASET_META.read_text(encoding="utf-8"))
        cfg_text = CFG.read_text(encoding="utf-8")
    except (OSError, json.JSONDecodeError) as e:
        fail(f"metadata/config unreadable: {e}")
    else:
        ds_id = dm.get("id", "")
        srcs = km.get("dataset_sources", [])
        if ds_id and ds_id in srcs:
            lines.append(f"OK: kernel dataset_sources include dataset id {ds_id!r}")
        else:
            fail(f"kernel dataset_sources {srcs} do not include dataset id {ds_id!r}")

        owners = {s.split("/")[0] for s in ([km.get("id", ""), ds_id, *srcs]) if "/" in s}
        if len(owners) == 1:
            lines.append(f"OK: consistent owner slug across metadata: {next(iter(owners))!r}")
        else:
            fail(f"inconsistent owner slugs across metadata: {sorted(owners)}")

        # Text-scan the config (no yaml dep): each split path must sit under the
        # dataset's Kaggle input dir, or the kernel reads the wrong files.
        ds_name = ds_id.split("/")[-1]
        want = f"/kaggle/input/{ds_name}/"
        cfg_lines = {ln.split(":", 1)[0].strip(): ln for ln in cfg_text.splitlines() if ":" in ln}
        misdirected = [k for k in ("train_file", "heldout_file", "public_file")
                       if want not in cfg_lines.get(k, "")]
        if ds_name and not misdirected:
            lines.append(f"OK: config split paths point at {want}")
        else:
            fail(f"config split paths not under {want}: {misdirected}")

    return ok, lines


def slug_check(strict: bool = False) -> tuple[bool, list[str]]:
    try:
        dm = json.loads(DATASET_META.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return False, [f"FAIL: dataset-metadata.json unreadable: {e}"]
    slug = dm.get("id", "").split("/")[0]
    if _is_placeholder(slug):
        msg = (f"owner slug is a placeholder: {slug!r} — set your real Kaggle "
               "username in sft/kaggle/*-metadata.json before pushing")
        if strict:
            return False, ["FAIL(strict): " + msg]
        return True, ["*** WARN *** " + msg]
    return True, [f"OK: owner slug set: {slug!r}"]


def run(strict: bool = False) -> int:
    ok_s, lines_s = structural_checks()
    ok_slug, lines_slug = slug_check(strict)
    for line in [*lines_s, *lines_slug]:
        print(line)
    rc = 0 if (ok_s and ok_slug) else 1
    print("PREFLIGHT: " + ("OK" if rc == 0 else "FAIL"))
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pre-push preflight for the R2e Kaggle SFT run")
    ap.add_argument("--strict", action="store_true",
                    help="a placeholder owner slug is a hard FAIL (for the pre-push run)")
    args = ap.parse_args(argv)
    raise SystemExit(run(strict=args.strict))


if __name__ == "__main__":
    main()
