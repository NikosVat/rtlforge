"""Pinned model ids for the baseline bake-off + the T4 dtype constraint."""

MODELS = {
    "qwen2.5-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "qwen2.5-coder-3b":   "Qwen/Qwen2.5-Coder-3B-Instruct",
    "qwen2.5-coder-7b":   "Qwen/Qwen2.5-Coder-7B-Instruct",
}

# HARD CONSTRAINT: Tesla T4 is compute capability 7.5 -> NO bfloat16.
# Any vLLM/transformers loader in this project MUST set dtype="float16".
DTYPE = "float16"
