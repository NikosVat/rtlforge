"""R3-2l STEP 1 — double_quant is a config knob, and both values REACH BitsAndBytesConfig.

train_qlora imports torch/transformers/peft/trl at module top; the host (and the offline gate
image) have none of them. So this installs tiny stand-in modules — the only real behaviour is a
recording BitsAndBytesConfig — then drives the actual build_model_and_tokenizer and reads back the
kwarg it constructed. Proves the plumbing (cfg -> bnb_4bit_use_double_quant) end to end, and that
the default (knob absent) stays True so R2e/R2f reproducibility is untouched.
"""
import sys
import types

import pytest


def _install_stubs(captured):
    """Minimal stand-ins for train_qlora's heavy deps. Returns {name: module} for sys.modules."""
    torch = types.ModuleType("torch")
    torch.float16 = "torch.float16"          # getattr(torch, "float16")
    torch.bfloat16 = "torch.bfloat16"
    torch.float32 = "torch.float32"

    datasets = types.ModuleType("datasets")
    datasets.Dataset = type("Dataset", (), {"from_dict": staticmethod(lambda d: d)})

    peft = types.ModuleType("peft")
    peft.LoraConfig = lambda **k: ("lora", k)
    peft.PeftModel = type("PeftModel", (), {})
    peft.prepare_model_for_kbit_training = lambda m, **k: m

    tf = types.ModuleType("transformers")
    tf.AutoModelForCausalLM = type(
        "AutoModelForCausalLM", (),
        {"from_pretrained": staticmethod(lambda *a, **k: types.SimpleNamespace())})
    tf.AutoTokenizer = type(
        "AutoTokenizer", (),
        {"from_pretrained": staticmethod(lambda *a, **k: types.SimpleNamespace(
            pad_token="<pad>", eos_token="<eos>"))})

    class _BnB:                               # the ONLY real behaviour: record its kwargs
        def __init__(self, **kw):
            captured.append(kw)

    tf.BitsAndBytesConfig = _BnB
    tf.TrainerCallback = type("TrainerCallback", (), {})   # module-level subclass needs a real base

    trl = types.ModuleType("trl")
    trl.SFTConfig = type("SFTConfig", (), {})
    trl.SFTTrainer = type("SFTTrainer", (), {})

    return {"torch": torch, "datasets": datasets, "peft": peft,
            "transformers": tf, "trl": trl}


_CFG = dict(base_model="stub", load_in_4bit=True, lora_r=8, lora_alpha=16,
            lora_dropout=0.0, lora_target_modules=["q_proj"])


def _build(cfg, monkeypatch):
    captured = []
    for name, mod in _install_stubs(captured).items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "sft.train_qlora", raising=False)
    import importlib
    tq = importlib.import_module("sft.train_qlora")
    monkeypatch.delitem(sys.modules, "sft.train_qlora", raising=False)  # don't leak stub-bound module
    tq.build_model_and_tokenizer(cfg)
    assert captured, "BitsAndBytesConfig was never constructed"
    return captured[0]


@pytest.mark.host_only   # sft.train_qlora imports yaml; not in the R0 image
def test_double_quant_true_reaches_bnb(monkeypatch):
    kw = _build({**_CFG, "double_quant": True}, monkeypatch)
    assert kw["bnb_4bit_use_double_quant"] is True


@pytest.mark.host_only   # sft.train_qlora imports yaml; not in the R0 image
def test_double_quant_false_reaches_bnb(monkeypatch):
    kw = _build({**_CFG, "double_quant": False}, monkeypatch)
    assert kw["bnb_4bit_use_double_quant"] is False


@pytest.mark.host_only   # sft.train_qlora imports yaml; not in the R0 image
def test_default_is_true_preserving_r2e_r2f(monkeypatch):
    kw = _build(dict(_CFG), monkeypatch)   # knob absent
    assert kw["bnb_4bit_use_double_quant"] is True
