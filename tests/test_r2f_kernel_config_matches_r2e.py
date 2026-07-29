"""The R2f kernel MUST share the R2e (r2e_7b_ep2) hyperparameters exactly.

Hyperparameters live in sft/configs/qlora_t4.yaml (LoRA rank/alpha/dropout, LR +
schedule, batch, grad-accum, max_length, precision, data seed, epochs, model). Both
kernels load that SAME file, so the hyperparameters are identical by construction —
this test PROVES that load is unchanged, and that the only real-run cfg.update
difference is the dataset path and the adapter output dir. If anything else differs,
the unit FAILS (a silently-different config would invalidate the R2f vs R1 compare).
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R2E = ROOT / "sft/kaggle/kernel.py"          # the r2e_7b_ep2 kernel
R2F = ROOT / "sft/kaggle/kernel_r2f.py"

CFG_LINE = r'load_cfg\(f"\{DATASET\}/sft/configs/qlora_t4\.yaml"\)'


def _realrun_update(src: str) -> dict:
    """The cfg.update(...) kwargs in the NON-smoke path (right after the qlora_t4 load)."""
    m = re.search(CFG_LINE + r"\s*\n\s*cfg\.update\((.*?)\)", src, re.S)
    assert m, "could not locate the qlora_t4.yaml load + cfg.update block"
    return dict(re.findall(r'(\w+)=f?"([^"]*)"', m.group(1)))


def test_both_load_the_same_hyperparam_yaml():
    r2e_src, r2f_src = R2E.read_text(encoding="utf-8"), R2F.read_text(encoding="utf-8")
    assert re.search(CFG_LINE, r2e_src), "R2e kernel must load qlora_t4.yaml"
    assert re.search(CFG_LINE, r2f_src), "R2f kernel must load the SAME qlora_t4.yaml"


def test_cfg_update_differs_only_in_dataset_and_output_dir():
    r2e = _realrun_update(R2E.read_text(encoding="utf-8"))
    r2f = _realrun_update(R2F.read_text(encoding="utf-8"))

    assert set(r2e) == set(r2f), f"cfg.update key set diverged: {set(r2e) ^ set(r2f)}"
    allowed = {"train_file", "output_dir"}
    differing = {k for k in r2e if r2e[k] != r2f[k]}
    assert differing <= allowed, f"kernel hyperparam block drifted beyond {allowed}: {differing}"

    # the intended changes, and nothing masquerading as them
    assert r2e["train_file"].endswith("/train.jsonl")
    assert r2f["train_file"].endswith("/train_r2f.jsonl")
    assert r2f["output_dir"].endswith("/r2f_adapter")
    # split paths (the eval, never a hyperparameter) stay identical
    assert r2e["heldout_file"] == r2f["heldout_file"]
    assert r2e["public_file"] == r2f["public_file"]
