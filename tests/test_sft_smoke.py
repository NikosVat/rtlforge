"""R2e decisive gate: smoke-train the QLoRA pipeline on a tiny model + prove
train/eval parity. Needs a CUDA GPU and the SFT stack; skips cleanly without them.
"""
from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("peft")
pytest.importorskip("transformers")

if not torch.cuda.is_available():
    pytest.skip("QLoRA smoke gate needs a CUDA GPU", allow_module_level=True)

from bake.prompts import build_prompt  # noqa: E402  (parity reference)
from sft.train_qlora import (  # noqa: E402
    build_prompt_str,
    format_dataset,
    generate_preds,
    load_cfg,
    train,
)

CFG_PATH = "sft/configs/qlora_smoke.yaml"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    cfg = load_cfg(CFG_PATH)
    cfg["max_steps"] = 2
    cfg["output_dir"] = str(tmp_path_factory.mktemp("smoke_out"))
    trainer = train(cfg)
    return cfg, trainer


def test_loss_finite_and_positive(trained):
    """Guards the trl completion-only loss-masking regression (all -100 -> 0/NaN)."""
    _, trainer = trained
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    assert losses, "no loss was logged"
    assert math.isfinite(losses[-1]) and losses[-1] > 0.0, losses


def test_adapter_reloads(trained):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    cfg, _ = trained
    base = AutoModelForCausalLM.from_pretrained(cfg["base_model"])
    peft_model = PeftModel.from_pretrained(base, cfg["output_dir"])
    assert peft_model is not None


def test_batch_masks_prompt_and_ends_in_one_eos(trained):
    _, trainer = trained
    tok = trainer.processing_class
    batch = next(iter(trainer.get_train_dataloader()))
    labels = batch["labels"][0]
    ids = batch["input_ids"][0]

    assert (labels == -100).any(), "prompt tokens must be masked to -100"
    assert (labels != -100).any(), "completion tokens must not all be masked"

    eos = tok.eos_token_id
    # Sequence ends in exactly one EOS (no missing / doubled EOS).
    assert int(ids[-1]) == eos, "last token must be EOS"
    assert int(ids[-2]) != eos, "must not end in a doubled EOS"


def test_prompt_parity_with_r1_builder(trained):
    """format_dataset's prompt == R1 build_prompt + chat template, byte-for-byte."""
    cfg, trainer = trained
    tok = trainer.processing_class
    rows = [json.loads(l) for l in open(cfg["train_file"], encoding="utf-8") if l.strip()]
    ds = format_dataset(cfg, tok)
    for i in range(3):
        r = rows[i]
        ref = tok.apply_chat_template(
            build_prompt({"prompt": r["prompt"], "dut_top": r["task_id"]}),
            tokenize=False,
            add_generation_prompt=True,
        )
        assert ds["prompt"][i] == ref
        assert ds["prompt"][i] == build_prompt_str(tok, r)


def test_generate_preds_wellformed(trained, tmp_path):
    cfg, _ = trained
    # 2 records with the eval schema (id + dut_top + prompt).
    split = tmp_path / "mini_held.jsonl"
    src = [json.loads(l) for l in open(cfg["heldout_file"], encoding="utf-8") if l.strip()]
    split.write_text("".join(json.dumps(r) + "\n" for r in src[:2]), encoding="utf-8")

    out = tmp_path / "preds.jsonl"
    generate_preds(cfg, cfg["output_dir"], str(split), str(out))

    lines = [json.loads(l) for l in open(out, encoding="utf-8") if l.strip()]
    assert len(lines) == 2
    for rec in lines:
        assert {"id", "prompt", "completion"} <= rec.keys()
        assert isinstance(rec["prompt"], str) and rec["prompt"]
