"""RTLForge R1 baseline bake-off runner.

Kept import-light on purpose: nothing here pulls in vLLM/torch at import time so
the whole test suite runs on a CPU host with no model. Model-calling lives behind
a lazy import inside bake.gen.build_vllm_generate_fn.
"""
