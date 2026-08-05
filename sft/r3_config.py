"""R3 run constants — the SINGLE committed source, shared by the Kaggle kernels AND the offline
(hermetic) analysis modules.

WHY THIS EXISTS (R3-2q-a). sft/eval/r3_screen_ingest.py used to reach into sft/kaggle/ for the arm
load config, the eval decode and the leg-A split table. Importing a KERNEL in order to verify a
screen is wrong twice over:

  * the hermetic verifier must not execute kernel code. Importing either kernel prints a banner,
    calls _bootstrap_payload() (which globs /kaggle/input and mutates sys.path), sets
    PYTORCH_CUDA_ALLOC_CONF in the process environment, and reads SMOKE / LEG / SCREEN_N / SHARD out
    of the environment into module state. None of that belongs in a verification path.
  * it made the ingest's behaviour depend on env vars that have nothing to do with the screen.

Moving the constants HERE does not create a second copy: the kernels import them from this module
and re-export the names they already published, so R3_ARM_LOAD_CONFIG stays exactly one dict (D56).
This module is import-safe everywhere — no torch, no network, no filesystem, no env reads.
"""

# Frozen R1c EVAL decode. The ONLY thing that differs between the R1c measurement and the R3
# baseline is the LOAD config; decode is byte-identical (== grade_r2f.R1C_DECODE).
GEN_MAX_NEW_TOKENS = 1024
R3_EVAL_DECODE = {"do_sample": False, "gen_max_new_tokens": GEN_MAX_NEW_TOKENS}

# THE single committed source for the arm's load config (Leg A). R3-3, when built, loads and evals
# under THIS exact dict rather than re-declaring one (D56, pre-registered BEFORE Leg B and before
# any R3 candidate/arm existed): double_quant=False is an inherited R2e-era hardcode with no
# methodological basis, Leg A's 197 rows stay the valid referent, and re-baselining under
# double_quant=True would cost a second ~1.75h run for no gain.
R3_ARM_LOAD_CONFIG = {
    "dtype": "float16",
    "load_in_4bit": True,
    "quant_type": "nf4",
    "double_quant": False,
    "compute_dtype": "float16",
    "device_map": "{'': 0}",
    "revision": None,          # HF default revision; pinned here if ever set explicitly
}

# The ARM's leg label, parallel to r3_p1_protocol.LEG_A = "A_4bit_nf4". Declared HERE, the single
# committed source (R3-2t step 3 spec), so the kernel that STAMPS it and the ingest that CHECKS it
# read one name and cannot drift into two.
R3_ARM_LEG = "R3_ARM_4bit_nf4"

# Split files as packaged in the payload; (filename, preds_schema split label). Leg A covers all
# three splits and runs FIRST (the required artifact must land before Leg B risks the clock).
LEG_A_SPLITS = (("held_out.jsonl", "held"), ("public.jsonl", "public"),
                ("r2f_probe.jsonl", "probe"))
LEG_B_SPLITS = (("public.jsonl", "public"),)
