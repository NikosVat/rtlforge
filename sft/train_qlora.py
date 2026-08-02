"""QLoRA SFT core for RTLForge R2e — importable, no Kaggle specifics.

TRAIN/EVAL PARITY IS THE WHOLE POINT of this unit: the prompt format and the
generation protocol here are byte-for-byte identical to R1's eval, because we
REUSE R1's prompt builder + reply parser instead of reinventing them.

  - Prompt builder: bake.prompts.build_prompt(problem) -> chat messages. This IS
    the function R1's bake-off fed to vLLM's llm.chat (which applies the model
    chat template with add_generation_prompt=True). We apply that same template
    via tokenizer.apply_chat_template(..., add_generation_prompt=True).
  - Reply parser: bake.prompts.extract_rtl — R1 graded the LAST ```verilog block.
    So the SFT target MUST be a ```verilog-fenced reply, or the tuned model would
    learn to emit raw RTL that extract_rtl cannot parse and every eval would fail.
  - Sampling: R1 pass@1 was greedy (temperature=0, max_tokens=1024). We generate
    greedy (do_sample=False), max_new_tokens from cfg (default 1024).

T4 (compute 7.5) has neither bf16 nor flash-attn: fp16 + sdpa + nf4 only.
"""
from __future__ import annotations

import json
import os

import torch
import yaml
from datasets import Dataset
from peft import (
    LoraConfig,
    PeftModel,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer

# R1 parity source — reuse, never reinvent.
from bake.prompts import build_prompt, wrap_rtl
from sft import preds_schema


class JsonlLossLogger(TrainerCallback):
    """Write per-step {step, loss, epoch, learning_rate} to a local JSONL, flushed
    each log step. Captures the loss trajectory the R2e_7b run lost (report_to='none'
    left no record). The file lands under output_dir, which is pulled back from Kaggle.
    """

    def __init__(self, path: str):
        self.path = path

    def on_train_begin(self, args, state, control, **kw):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        open(self.path, "w", encoding="utf-8").close()  # truncate for a clean run

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs or "loss" not in logs:  # skip eval/final-summary logs (no 'loss')
            return
        row = {
            "step": state.global_step,
            "loss": logs.get("loss"),
            "epoch": logs.get("epoch"),
            "learning_rate": logs.get("learning_rate"),
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()


def print_train_log_sentinels(log_history) -> None:
    """Dump the full loss trajectory to stdout between explicit sentinels. Stdout is
    captured in Kaggle's committed notebook log even when /kaggle/working files are
    dropped, so this is the RELIABLE channel (train_log.jsonl has been lost twice)."""
    print("=== TRAIN_LOG_BEGIN ===", flush=True)
    for row in log_history:
        print(json.dumps(row), flush=True)
    print("=== TRAIN_LOG_END ===", flush=True)


def load_cfg(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _problem(rec: dict) -> dict:
    """Adapt any record to the dict bake.prompts.build_prompt expects.

    Eval split records carry 'dut_top'. Train corpus records don't, but their
    'task_id' IS the module name (verified invariant of the R2 corpus).
    """
    return {"prompt": rec["prompt"], "dut_top": rec.get("dut_top") or rec["task_id"]}


def build_prompt_str(tokenizer, rec: dict) -> str:
    """The exact prompt string R1 fed the model: R1 messages + chat template."""
    return tokenizer.apply_chat_template(
        build_prompt(_problem(rec)),
        tokenize=False,
        add_generation_prompt=True,
    )


def build_model_and_tokenizer(cfg: dict):
    """Load base + tokenizer + LoRA config, honoring cfg knobs.

    4-bit nf4 + device_map + kbit-prep when cfg['load_in_4bit'] (the T4 path);
    otherwise a plain fp32/fp16 load on cfg['device'] (the CPU smoke path). LoRA
    is attached the same way in both branches.
    """
    dtype = getattr(torch, cfg.get("torch_dtype", "float16"))
    attn = cfg.get("attn_implementation", "sdpa")
    # double_quant is a config knob (R3-2l, D56). Default True preserves R2e/R2f reproducibility —
    # it was a hardcode; the R3 arm sets it False (see kernel_r3.R3_ARM_LOAD_CONFIG).
    double_quant = cfg.get("double_quant", True)
    if cfg.get("load_in_4bit"):
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=double_quant,
            bnb_4bit_compute_dtype=torch.float16,  # T4: fp16, NEVER bf16
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg["base_model"],
            quantization_config=bnb,
            dtype=torch.float16,
            attn_implementation=attn,  # T4: sdpa, NEVER flash_attention_2
            device_map={"": 0},
            use_cache=False,
        )
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg["base_model"],
            torch_dtype=dtype,
            attn_implementation=attn,  # smoke: eager (no sdpa/flash needed on CPU)
            use_cache=False,
        ).to(cfg.get("device", "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    lora = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=cfg["lora_target_modules"],
    )
    return model, tokenizer, lora


def format_dataset(cfg: dict, tokenizer) -> Dataset:
    """train.jsonl -> Dataset(prompt, completion), prompt via R1 build_prompt."""
    rows = _read_jsonl(cfg["train_file"])
    prompts = [build_prompt_str(tokenizer, r) for r in rows]
    completions = [wrap_rtl(r["completion"]) for r in rows]  # inverse of extract_rtl
    assert prompts and completions, "empty training dataset"
    return Dataset.from_dict({"prompt": prompts, "completion": completions})


def train(cfg: dict) -> SFTTrainer:
    """QLoRA SFT. cfg['max_steps'] (optional) overrides epochs for the smoke run."""
    model, tokenizer, lora = build_model_and_tokenizer(cfg)
    dataset = format_dataset(cfg, tokenizer)
    on_cuda = cfg.get("device", "cuda:0").startswith("cuda")
    args_kwargs = dict(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg.get("num_train_epochs", 3),
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_ratio=cfg["warmup_ratio"],
        weight_decay=cfg["weight_decay"],
        logging_steps=cfg["logging_steps"],
        optim=cfg["optim"],
        max_length=cfg["max_length"],
        packing=cfg["packing"],
        completion_only_loss=cfg["completion_only_loss"],  # masks prompt to -100
        gradient_checkpointing=on_cuda,  # off on CPU smoke (no memory pressure)
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=cfg.get("seed", 3407),
        fp16=(on_cuda and cfg.get("torch_dtype") == "float16"),  # T4 only, NEVER bf16
        bf16=False,          # T4 (Turing) has no bf16; also stops trl's auto-bf16 default
        use_cpu=not on_cuda,  # CPU smoke: satisfies the bf16/gpu validation guard
        report_to="none",
        save_strategy="no",
    )
    if "max_steps" in cfg:
        args_kwargs["max_steps"] = cfg["max_steps"]
    args = SFTConfig(**args_kwargs)
    trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, peft_config=lora)
    # R2e-6: capture the per-step loss trajectory to a local JSONL under output_dir.
    trainer.add_callback(JsonlLossLogger(os.path.join(cfg["output_dir"], "train_log.jsonl")))
    ####
    # --- ΚΩΔΙΚΑΣ CLAUDE ΓΙΑ ΔΙΑΓΝΩΣΗ ΚΑΙ FIX ---
    from collections import Counter
    import torch as _t

    _trainable = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
    print("[dtype] TRAINABLE:", Counter(str(p.dtype) for _, p in _trainable), flush=True)
    for _n, _p in _trainable[:15]:
        print(f"   {_p.dtype}  {_n}", flush=True)
    print("[dtype] ALL:", Counter(str(p.dtype) for p in trainer.model.parameters()), flush=True)
    print("[dtype] quant_config:", getattr(trainer.model.config, "quantization_config", None), flush=True)

    _cast = 0
    for _n, _p in trainer.model.named_parameters():
        if _p.requires_grad and _p.dtype == _t.bfloat16:
            _p.data = _p.data.to(_t.float32)
            _cast += 1
    print(f"[dtype] cast {_cast} trainable bf16 params -> fp32", flush=True)
    # -------------------------------------------

    trainer.train()  # (Αυτή η γραμμή υπήρχε ήδη, απλά βεβαιώσου ότι ο κώδικας μπήκε ΑΠΟ ΠΑΝΩ της)
    
    trainer.save_model(cfg["output_dir"])  # PEFT adapter
    tokenizer.save_pretrained(cfg["output_dir"])
    # R2e-7: also emit the trajectory to stdout (survives Kaggle /kaggle/working drops).
    print_train_log_sentinels(trainer.state.log_history)
    return trainer


def _load_for_infer(cfg: dict, adapter_dir):
    """Base + LoRA adapter, in eval mode, on cfg's device/quant path."""
    model, tokenizer, _ = build_model_and_tokenizer(cfg)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tokenizer


def generate_preds(cfg: dict, adapter_dir, split_file, out_path=None, *,
                   limit=None, model=None, tokenizer=None) -> list[dict]:
    """Base+adapter, R1 prompts, greedy generate -> canonical preds rows.

    Emits the single-sourced preds schema {id, split, completion} (see
    sft.preds_schema); the grader re-runs extract_rtl, so no rtl/abstained here.
    `limit` caps rows per split (SMOKE subset); pass a preloaded model+tokenizer
    to avoid reloading when generating several splits.
    """
    if model is None or tokenizer is None:
        model, tokenizer = _load_for_infer(cfg, adapter_dir)

    recs = _read_jsonl(split_file)
    if limit is not None:
        recs = recs[:limit]
    split = preds_schema.split_of(split_file)
    max_new = cfg.get("gen_max_new_tokens", 1024)  # R1 used max_tokens=1024

    rows = []
    for r in recs:
        prompt = build_prompt_str(tokenizer, r)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,  # greedy == R1 temperature=0
                pad_token_id=tokenizer.pad_token_id,
            )
        text = tokenizer.decode(
            gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        rows.append(preds_schema.make_row(r["id"], split, text))

    if out_path is not None:
        preds_schema.write(rows, out_path)
    return rows


def write_all_preds(cfg: dict, adapter_dir, out_path, *, limit=None) -> list[dict]:
    """Generate BOTH eval splits with ONE model load, into a single preds.jsonl.

    This is what the kernel writes to /kaggle/working/preds.jsonl (full run) and,
    with limit=2, the SMOKE end-to-end rehearsal (train -> adapter -> preds).
    """
    model, tokenizer = _load_for_infer(cfg, adapter_dir)
    rows = []
    for split_file in (cfg["heldout_file"], cfg["public_file"]):
        rows += generate_preds(cfg, adapter_dir, split_file,
                               limit=limit, model=model, tokenizer=tokenizer)
    preds_schema.write(rows, out_path)
    return rows
