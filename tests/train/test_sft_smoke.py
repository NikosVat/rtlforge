"""R2e CPU logic-smoke gate: runs the SAME pipeline with quantization OFF, on CPU,
tiny model, 2 steps. Validates format/parity/masking/fence/adapter/generate. The
4-bit/T4 path is smoke-tested separately on Kaggle (kernel SMOKE pre-flight).

Not in the default host suite (pyproject addopts --ignore=tests/train); it runs
only via scripts/unit_gate.sh in the .venv-train stack.
"""
from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from bake.prompts import build_prompt, extract_rtl, wrap_rtl  # noqa: E402
from sft.train_qlora import (  # noqa: E402
    build_prompt_str,
    format_dataset,
    generate_preds,
    load_cfg,
    train,
)

CFG_PATH = "sft/configs/qlora_smoke.yaml"
FALLBACK_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"  # cached from R1 if 0.5B unreachable


def _pick_base(model_id: str) -> str:
    """Prefer the tiny 0.5B; fall back to the 1.5B if it can't be fetched."""
    from transformers import AutoTokenizer

    for mid in (model_id, FALLBACK_MODEL):
        try:
            AutoTokenizer.from_pretrained(mid)
            return mid
        except Exception:
            continue
    return model_id  # let the real load surface the error


@pytest.fixture(scope="module")
def cfg_base():
    cfg = load_cfg(CFG_PATH)
    cfg["base_model"] = _pick_base(cfg["base_model"])
    return cfg


@pytest.fixture(scope="module")
def trained(cfg_base, tmp_path_factory):
    cfg = dict(cfg_base)
    cfg["output_dir"] = str(tmp_path_factory.mktemp("smoke_out"))
    trainer = train(cfg)  # cfg carries max_steps: 2
    return cfg, trainer


def test_fence_roundtrip():
    """Locks D20/D21: extract_rtl is the exact inverse of wrap_rtl on raw RTL."""
    rows = [json.loads(l) for l in open("sft/data/train.jsonl", encoding="utf-8")][:3]
    for r in rows:
        raw = r["completion"]
        rtl, abstained = extract_rtl(wrap_rtl(raw))
        assert not abstained
        assert rtl == raw


def test_prompt_parity_with_r1_builder(cfg_base):
    """format_dataset prompt == R1 build_prompt + chat template, byte-for-byte."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg_base["base_model"])
    rows = [json.loads(l) for l in open(cfg_base["train_file"], encoding="utf-8") if l.strip()]
    ds = format_dataset(cfg_base, tok)
    for i in range(3):
        r = rows[i]
        ref = tok.apply_chat_template(
            build_prompt({"prompt": r["prompt"], "dut_top": r["task_id"]}),
            tokenize=False,
            add_generation_prompt=True,
        )
        assert ds["prompt"][i] == ref
        assert ds["prompt"][i] == build_prompt_str(tok, r)


def test_batch_masks_prompt_and_ends_in_one_eos(trained):
    _, trainer = trained
    tok = trainer.processing_class
    batch = next(iter(trainer.get_train_dataloader()))
    labels = batch["labels"][0]
    ids = batch["input_ids"][0]

    assert (labels == -100).any(), "prompt tokens must be masked to -100"
    assert (labels != -100).any(), "completion tokens must not all be masked"

    eos = tok.eos_token_id
    assert int(ids[-1]) == eos, "last token must be EOS"
    assert int(ids[-2]) != eos, "must not end in a doubled EOS"


def test_loss_finite_and_adapter_reloads(trained):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    cfg, trainer = trained
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    assert losses, "no loss was logged"
    assert math.isfinite(losses[-1]) and losses[-1] > 0.0, losses

    base = AutoModelForCausalLM.from_pretrained(cfg["base_model"])
    peft_model = PeftModel.from_pretrained(base, cfg["output_dir"])
    assert peft_model is not None


def test_train_log_jsonl_captured(trained):
    """R2e-6: the JsonlLossLogger callback records the loss trajectory to
    output_dir/train_log.jsonl so the next run can't repeat the R2e-5 blind spot."""
    import os

    cfg, _ = trained
    path = os.path.join(cfg["output_dir"], "train_log.jsonl")
    assert os.path.exists(path), "train_log.jsonl not written under output_dir"
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    assert rows, "train_log.jsonl is empty"
    r = rows[0]
    assert {"step", "loss", "epoch", "learning_rate"} <= r.keys(), r
    assert isinstance(r["step"], int) and r["step"] >= 1, r
    assert r["loss"] is not None and math.isfinite(r["loss"]), r


def test_train_log_stdout_sentinels(trained, capsys):
    """R2e-7: the trajectory is ALSO emitted to stdout between sentinels (the reliable
    channel when Kaggle drops /kaggle/working). Re-emit the REAL trained log_history via
    the same helper train() uses, and confirm a finite-loss row sits between them."""
    from sft.train_qlora import print_train_log_sentinels

    _, trainer = trained
    print_train_log_sentinels(trainer.state.log_history)
    out = capsys.readouterr().out
    assert "=== TRAIN_LOG_BEGIN ===" in out, out
    assert "=== TRAIN_LOG_END ===" in out, out
    body = out.split("=== TRAIN_LOG_BEGIN ===", 1)[1].split("=== TRAIN_LOG_END ===", 1)[0]
    rows = [json.loads(l) for l in body.splitlines() if l.strip().startswith("{")]
    assert any("loss" in r and math.isfinite(r["loss"]) for r in rows), rows


def test_generate_preds_wellformed(trained, tmp_path):
    cfg, _ = trained
    split = tmp_path / "mini_held.jsonl"
    src = [json.loads(l) for l in open(cfg["heldout_file"], encoding="utf-8") if l.strip()]
    split.write_text("".join(json.dumps(r) + "\n" for r in src[:2]), encoding="utf-8")

    out = tmp_path / "preds.jsonl"
    generate_preds(cfg, cfg["output_dir"], str(split), str(out))

    lines = [json.loads(l) for l in open(out, encoding="utf-8") if l.strip()]
    assert len(lines) == 2
    for rec in lines:
        assert {"id", "split", "completion"} == rec.keys()  # canonical preds schema
        assert rec["split"] == "held"
        assert isinstance(rec["completion"], str)
        extract_rtl(rec["completion"])  # parser runs on the output without error
