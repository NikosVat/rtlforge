"""Generation runner. generate_fn is INJECTED — no model import at module load.

The only place vLLM/torch is touched is inside build_vllm_generate_fn, which is
lazily imported and never called by any test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bake.models import DTYPE, MODELS
from bake.prompts import build_prompt, extract_rtl


def run_generation(problems, generate_fn, n_samples: int = 1, seed: int = 0) -> list[dict]:
    """Greedy pass@1: one reply per problem via the injected generate_fn.

    Each problem must carry its own "split" (set by load_tasks). Returns a list of
    {id, split, rtl, abstained}. n_samples>1 is reserved for a future pass@k run;
    greedy decoding makes extra samples identical, so we take one.
    """
    gens = []
    for p in problems:
        text = generate_fn(build_prompt(p))
        rtl, abstained = extract_rtl(text)
        gens.append({
            "id": p["id"],
            "split": p.get("split", "public"),
            "rtl": rtl,
            "abstained": abstained,
        })
    return gens


def load_tasks(paths) -> list[dict]:
    """Read one or more task jsonl files, tagging each problem's split by filename.

    A file whose name contains 'held' is the held-out split; everything else is
    public. Accepts a comma-separated string or an iterable of paths.
    """
    if isinstance(paths, (str, Path)):
        paths = str(paths).split(",")
    out = []
    for path in paths:
        path = Path(path)
        split = "held_out" if "held" in path.name.lower() else "public"
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    p["split"] = split
                    out.append(p)
    return out


def build_vllm_generate_fn(model_id: str, dtype: str = DTYPE, tensor_parallel_size: int = 1,
                           temperature: float = 0.0, max_tokens: int = 1024):
    """Return generate_fn(messages)->text backed by a vLLM model. Lazy import.

    Greedy (temperature 0) by default for a reproducible pass@1. NOT called by any
    test — importing this module must stay free of vLLM/torch.
    """
    import vllm  # noqa: PLC0415 — deliberately lazy so tests never need vLLM

    llm = vllm.LLM(model=model_id, dtype=dtype, tensor_parallel_size=tensor_parallel_size)
    params = vllm.SamplingParams(temperature=temperature, max_tokens=max_tokens)

    def generate_fn(messages):
        out = llm.chat(messages, params)
        return out[0].outputs[0].text

    return generate_fn


def main(argv=None):
    ap = argparse.ArgumentParser(description="RTLForge R1b generation runner")
    ap.add_argument("--model", required=True, choices=sorted(MODELS), help="model key")
    ap.add_argument("--tasks", required=True, help="comma-separated task jsonl files")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args(argv)

    problems = load_tasks(args.tasks)
    generate_fn = build_vllm_generate_fn(MODELS[args.model])
    gens = run_generation(problems, generate_fn)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "generations.jsonl").open("w", encoding="utf-8") as f:
        for g in gens:
            f.write(json.dumps(g) + "\n")
    print(f"wrote {len(gens)} generations -> {out_dir / 'generations.jsonl'}")


if __name__ == "__main__":
    main()
