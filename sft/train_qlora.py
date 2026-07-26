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
from pathlib import Path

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
)
from trl import SFTConfig, SFTTrainer

# R1 parity source — reuse, never reinvent.
from bake.prompts import build_prompt, extract_rtl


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


def _fenced(rtl: str) -> str:
    """R1 replies were ```verilog blocks; extract_rtl parses the last one."""
    return f"```verilog\n{rtl}\n```"


def build_model_and_tokenizer(cfg: dict):
    """4-bit nf4 base + kbit-prep + LoRA config. Returns (model, tokenizer, lora)."""
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # T4: fp16, NEVER bf16
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        quantization_config=bnb,
        attn_implementation="sdpa",  # T4: sdpa, NEVER flash_attention_2
        device_map={"": 0},
        use_cache=False,
    )
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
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
    completions = [_fenced(r["completion"]) for r in rows]
    assert prompts and completions, "empty training dataset"
    return Dataset.from_dict({"prompt": prompts, "completion": completions})


def train(cfg: dict) -> SFTTrainer:
    """QLoRA SFT. cfg['max_steps'] (optional) overrides epochs for the smoke run."""
    model, tokenizer, lora = build_model_and_tokenizer(cfg)
    dataset = format_dataset(cfg, tokenizer)
    args = SFTConfig(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg.get("num_train_epochs", 3),
        max_steps=cfg.get("max_steps", -1),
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
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=cfg.get("seed", 3407),
        fp16=True,  # T4-safe mixed precision, NEVER bf16
        report_to="none",
        save_strategy="no",
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, peft_config=lora)
    trainer.train()
    trainer.save_model(cfg["output_dir"])  # PEFT adapter
    tokenizer.save_pretrained(cfg["output_dir"])
    return trainer


def generate_preds(cfg: dict, adapter_dir, split_file, out_path) -> list[dict]:
    """Base+adapter, R1 prompts, greedy generate. Writes {id,prompt,completion,...}.

    Also emits split/rtl/abstained so the offline R0 grader (bake.grade) can score
    the file directly. rtl/abstained come from R1's extract_rtl (parity).
    """
    model, tokenizer, _ = build_model_and_tokenizer(cfg)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()

    recs = _read_jsonl(split_file)
    split = "held_out" if "held" in Path(split_file).name.lower() else "public"
    max_new = cfg.get("gen_max_new_tokens", 1024)  # R1 used max_tokens=1024

    out = []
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
        rtl, abstained = extract_rtl(text)
        out.append({
            "id": r["id"],
            "split": split,
            "prompt": prompt,
            "completion": text,
            "rtl": rtl,
            "abstained": abstained,
        })

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    return out
