"""Kaggle dual-T4 entrypoint for RTLForge R3 CANDIDATE GENERATION. Human-triggered.

NO TRAINING happens here. R3 initializes from BASE (Qwen/Qwen2.5-Coder-7B-Instruct); the
R2f adapter is a retained NEGATIVE-result artifact and is NOT loaded. This kernel does two
things and emits exactly two outputs: (1) SAMPLED candidate completions for the R3 pool,
and (2) a $0 base-model per-corpus loss piggyback (forward passes only).

CRITICAL DECODING DISTINCTION (read this before touching any decode knob):
  * CANDIDATE GENERATION is SAMPLED — R3_SAMPLING_DECODE below: k=8 per prompt, temperature
    0.8, top_p 0.95, base seed 20260729, and a DISTINCT per-candidate seed (20260729 +
    candidate_idx) recorded on every row. Sampling is what makes candidates DIFFER so the
    verifier can rank them into preference pairs.
  * This is NOT the eval decode config. The R1c EVAL decode (R3_EVAL_DECODE == the frozen
    greedy do_sample=False, gen_max_new_tokens=1024 that produced the 0.381 baseline) is
    UNTOUCHED by this unit. Nothing in this kernel evaluates public/held/probe or reads the
    sampling config for grading. The eval path stays byte-identical to R1c
    (asserted by sft.eval.grade_r2f.assert_decode_parity + tests/test_r3_decode_separation.py).

FAIL-FAST PREFLIGHT: reuses sft.kaggle.kernel_r2f._preflight VERBATIM (hash-pinned payload
check, exactly-one-dataset glob, STALE DATASET message) — run FIRST, before any pip/network/
torch, in both smoke and full paths. The R3 pool file (r3_prompt_pool.jsonl) was added to the
shared payload_manifest.json (not a fork). Module top-level is import-safe (no torch/GPU) so
host tests can import it.

BASE-LOSS PIGGYBACK (the deferred $0 measurement from R2-CLOSE gap ii): compute the base
model's mean token-level loss on the 40-item sample of the 501 ORIGINALS vs the 270
templated SEQUENTIAL answers (the pool references, tagged by `source`). If base loss is
already low on the templated sequential answers, that directly explains R2f's 0.137 opening
loss as a low-entropy-corpus effect, not new capability. Emitted between stdout sentinels
=== BASELOSS_BEGIN === / === BASELOSS_END ===.

RUNTIME BUDGET + RESUMABLE SHARDING (R3-2c — make a doomed run fail cheap):
  * THROUGHPUT PROBE: after PROBE_CANDIDATES completions the kernel measures observed
    s/candidate, projects THIS session's full wall time, prints one `[budget] ...` line, and
    ABORTS (non-zero exit, remediation printed) if the projection exceeds GEN_BUDGET_HOURS.
    Both SMOKE and full paths run the probe, so the operator sees the projection BEFORE
    committing a session. GEN_BUDGET_HOURS / PROBE_CANDIDATES are pre-registered (DECISIONS)
    so neither can be tuned post-hoc.
  * INCREMENTAL, RESUMABLE WRITES: every candidate is appended+flushed as produced (never
    2800 buffered in RAM), so a killed session leaves VALID partial JSONL; a re-run skips the
    (prompt_id, candidate_idx) pairs already on disk. Progress printed every 25 prompts.
  * SHARDING: env SHARD="i/N" restricts this session to a subset of the pool. The pool is
    partitioned by INDEX over prompt_ids sorted LEXICOGRAPHICALLY (ascending str sort); prompt
    at sorted-index k belongs to shard (k % N). Output goes to r3_candidates.part<i>of<N>.jsonl,
    later concatenated by sft.pref.merge_candidates. Sharding CANNOT change any candidate's
    content because the per-candidate seed is position-independent (see _candidate_seed): it is
    a pure function of candidate_idx alone, never of prompt order or the running counter.
"""
# ---- RUN MODE (line rewritten by build_and_push.sh — do not reformat) ----
SMOKE = False   # SMOKE_FLAG_LINE
PINNED_MANIFEST_SHA = ""   # PINNED_MANIFEST_SHA_LINE
import glob  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

# Kernel identity — printed as the FIRST executable statement, ahead of the bootstrap and every
# sft import, so a wrong-kernel run (e.g. the R2f training kernel, a CLOSED NEGATIVE arm) and an
# import-time crash are BOTH attributable to a named kernel (R3-2f).
KERNEL_UNIT = "R3-2"
KERNEL_IDENTITY = f"[kernel] unit={KERNEL_UNIT} script=kernel_r3.py"
# R3-2q-a: guarded by __main__ so that IMPORTING this module is silent (a verifier that imported a
# kernel used to emit a second, spurious kernel banner into the analysis log). The guard sits HERE,
# textually ahead of the bootstrap and every sft import, so the R3-2f invariant is untouched: on a
# real run this is still the first executable statement, and an import-time crash still names it.
if __name__ == "__main__":
    print(KERNEL_IDENTITY, flush=True)

# ---- BOOTSTRAP: put the payload on sys.path BEFORE any sft.* import (R3-2f) ------------------
# On Kaggle the pushed script is /kaggle/src/script.py and THE REPO DOES NOT EXIST — every sft.*
# module comes from the attached dataset. This cannot use _preflight: _preflight resolves DATASET
# but lives behind the very path it would resolve. DELIBERATELY DUMB — it resolves a path and
# nothing else (no hashes, no row counts); verification remains _preflight's job and still runs as
# the first statement of main(). Duplicated verbatim in kernel_r3_baseline.py because, by
# construction, neither kernel can import the other before this has run.
PAYLOAD_SLUG = "rtlforge-sft-r2e"   # dataset slug, from sft/kaggle/dataset-metadata.json
MANIFEST_NAME = "payload_manifest.json"   # a root is valid only if THIS sits directly under it


def _list_input_tree(root, maxdepth=3):
    """`root` walked to maxdepth as printable lines, so a 0-match bootstrap diagnoses itself."""
    if not os.path.isdir(root):
        return f"{root} MISSING"
    out = []
    for dp, dns, fns in os.walk(root):
        rel = os.path.relpath(dp, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        out.append(f"{'  ' * depth}{os.path.basename(dp) or dp}/ files={sorted(fns)}")
        dns.sort()
        if depth >= maxdepth:
            dns[:] = []
    return "\n".join(out)


def _bootstrap_payload(input_root="/kaggle/input"):
    if importlib.util.find_spec("sft") is not None:
        return None       # already importable (repo checkout, or bootstrapped) — nothing to do
    # The payload mounts NESTED at {input_root}/datasets/<owner>/<slug>, not the shallow
    # {input_root}/<slug> the old glob assumed (R3-2h). Accept both, nested first so it wins; a
    # candidate counts only if payload_manifest.json sits DIRECTLY under it (a slug-shaped dir with
    # no payload must NOT satisfy the glob), and realpath-dedup so one mount seen twice is one root.
    cands = (glob.glob(os.path.join(input_root, "datasets", "*", PAYLOAD_SLUG))
             + glob.glob(os.path.join(input_root, PAYLOAD_SLUG)))
    valid, seen = [], set()
    for p in cands:
        rp = os.path.realpath(p)
        if os.path.isfile(os.path.join(p, MANIFEST_NAME)) and rp not in seen:
            seen.add(rp)
            valid.append(p)
    if not valid:
        raise RuntimeError(
            f"[bootstrap] payload root not found for slug={PAYLOAD_SLUG} (no dir with "
            f"{MANIFEST_NAME}). {input_root} to depth 3:\n{_list_input_tree(input_root)}")
    if len(valid) > 1:
        raise RuntimeError(
            f"[bootstrap] >1 distinct payload root for slug={PAYLOAD_SLUG}: {valid} — attach "
            "exactly one current dataset version (sft/kaggle/R3_RUN.md).")
    print(f"[bootstrap] payload root={valid[0]}", flush=True)
    sys.path.insert(0, valid[0])
    return valid[0]


_bootstrap_payload()

# REUSE the R2f-2b payload machinery verbatim (do NOT reimplement it).
from sft.kaggle.kernel_r2f import (  # noqa: E402
    WORKING, _dump_pip_freeze, _hw_check, _pip_install_lock, _preflight,
)
from sft.preds_schema import SMOKE_FIELD  # noqa: E402
from sft.r3_config import (  # noqa: E402  — THE single source (R3-2q-a); re-exported below
    GEN_MAX_NEW_TOKENS, R3_ARM_LOAD_CONFIG, R3_EVAL_DECODE,
)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
SMOKE = os.environ.get("SMOKE", "1" if SMOKE else "0") not in ("", "0", "false", "False")

BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"   # R3 inits from BASE, not the R2f adapter
SAMPLING_SEED = 20260729
K = 8                                            # candidates sampled per prompt

# Runtime-budget guard (PRE-REGISTERED in docs/DECISIONS before any real timing is observed, so
# neither can be tuned post-hoc). GEN_BUDGET_HOURS leaves headroom inside a 12h Kaggle session.
GEN_BUDGET_HOURS = 9.0
PROBE_CANDIDATES = 16          # completions to time before projecting the full-session wall clock
# The probe times the FIRST PROBE_CANDIDATES completions, which run FASTER than the realized mean
# (warm cache, short early prompts, no accumulating fragmentation). On the real R3-2d baseline the
# probe read 21.5 s/cand but leg A realized 31.8 s/cand (6270.6s / 197) — a ~48% underestimate. The
# projection is therefore made CONSERVATIVE by a fixed, pre-registered factor (D52): it is NOT tuned
# to make a job fit — 21.5 * 1.5 = 32.25 s/cand just covers the 31.8 observed. Re-check, never
# re-tune: _run_leg logs the realized s/cand at each leg's end so this factor can be re-derived.
PROBE_SAFETY_FACTOR = 1.5
PROGRESS_EVERY = 25           # print a [gen] progress line every N prompts
# SHARD="i/N" (env) restricts this session to a subset of the pool; None => the whole pool.
SHARD = (os.environ.get("SHARD", "") or "").strip() or None

# --- the two NAMED, DISTINCT decode configs (kept apart on purpose) -----------
# Candidate generation: SAMPLED. This config is READ ONLY by the generation path.
R3_SAMPLING_DECODE = {
    "do_sample": True, "temperature": 0.8, "top_p": 0.95,
    "num_candidates": K, "base_seed": SAMPLING_SEED, "gen_max_new_tokens": GEN_MAX_NEW_TOKENS,
}
# Eval decode: the FROZEN R1c greedy config (do_sample=False). IMPORTED from sft.r3_config and
# re-exported here for provenance; this kernel never evaluates, so it is never used to decode — it
# documents what stays fixed.

# LOAD CONFIG — first-class, ASSERTED (R3-2d). R1c's 0.381 baseline was measured on an
# UNQUANTIZED float16 base (bake/models.py DTYPE, bake/gen.py vllm.LLM(dtype=float16)); this
# kernel loads 4-bit NF4. That difference was invisible to grade_r2f.assert_decode_parity, which
# compared only decode kwargs — the R3-2c/D38 confound. Every generation artifact now RECORDS this
# block and the parity guard compares it, so a load-config difference can never again go unnoticed.
# _load_base builds the loader FROM this dict AND records what the model ACTUALLY reported
# (derive_load_config), so the recorded config cannot drift from the load — even by a self-report.
#
# R3_ARM_LOAD_CONFIG is THE single committed source for the arm's load config (Leg A). R3-3, when
# built, loads and evals under THIS exact dict rather than re-declaring one (D56, pre-registered
# BEFORE Leg B and before any R3 candidate/arm existed): double_quant=False is an inherited R2e-era
# hardcode with no methodological basis, Leg A's 197 rows stay the valid referent, and re-baselining
# under double_quant=True would cost a second ~1.75h run for no gain. LOAD_CONFIG aliases it so the
# kernel — and any future arm — read ONE dict, never a re-declared copy that could silently diverge.
# R3-2q-a moved the literal to sft/r3_config.py (imported above) so the OFFLINE verifier can read
# it without importing kernel code; the name below is a RE-EXPORT, not a second declaration.
LOAD_CONFIG = R3_ARM_LOAD_CONFIG
META_NAME = "r3_candidates.meta.json"   # sidecar run-config record (STEP 1 contract)

BASELOSS_BEGIN = "=== BASELOSS_BEGIN ==="
BASELOSS_END = "=== BASELOSS_END ==="
BASELOSS_N_ORIGINALS = 40   # fixed 40-item sample of the 501 originals

def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _candidate_seed(idx: int) -> int:
    """Per-candidate seed, recorded on every row (reproducible sampling).

    POSITION-INDEPENDENT: a pure function of candidate_idx ALONE — not of prompt order, not of
    a running counter. This is the invariant that makes sharding and resume sound (R3-2c STEP 1):
    the seed for a given (prompt_id, candidate_idx) is identical whether that prompt is generated
    first, last, in a shard, or alone. Do NOT reintroduce prompt/order dependence — the validator
    also pins seed == SAMPLING_SEED + candidate_idx (the sampled-band decode-separation invariant).
    """
    return SAMPLING_SEED + idx


def _render(tokenizer, prompt: str) -> str:
    """Format a task prompt with the model's chat template (R1c parity)."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def derive_load_config(model, *, device_map, revision) -> dict:
    """Read the ACTUAL load config OFF a loaded HF model, so a recorded artifact reflects how the
    model REALLY loaded — not a hand-written dict that can silently disagree with it (the D54
    double_quant loophole: R2f RECORDED a config it did not run under). The quant-critical fields
    (dtype + the 4-bit nf4 block) are read from the model object; two fields CANNOT be recovered
    from it and are therefore passed through from the request:
      - device_map: model.hf_device_map is a RESOLVED per-submodule placement, not the "auto" /
        "{'': 0}" REQUEST form we record — deriving it would misreport 'auto' as a device dict.
      - revision: the resolved commit hash is not stored on the model/config object.
    Everything a self-report could lie about (double_quant, quant_type, compute_dtype, 4-bit-ness,
    dtype) is the model's own truth; the two pass-through fields are documented as such."""
    def _dt(x):  # torch.float16 / "torch.float16" / "float16" -> "float16"
        return str(x).replace("torch.", "") if x is not None else None
    qc = getattr(getattr(model, "config", None), "quantization_config", None)
    if qc is not None and not isinstance(qc, dict):
        qc = qc.to_dict()
    in_4bit = bool(qc and qc.get("load_in_4bit"))
    model_dtype = getattr(model, "dtype", None) or getattr(model.config, "torch_dtype", None)
    return {
        "dtype": _dt(model_dtype),
        "load_in_4bit": in_4bit,
        "quant_type": qc.get("bnb_4bit_quant_type") if in_4bit else None,
        "double_quant": bool(qc.get("bnb_4bit_use_double_quant")) if in_4bit else False,
        "compute_dtype": _dt(qc.get("bnb_4bit_compute_dtype")) if in_4bit else _dt(model_dtype),
        "device_map": device_map,
        "revision": revision,
    }


ARM_QUANT_KEYS = ("dtype", "load_in_4bit", "quant_type", "double_quant", "compute_dtype")


def assert_arm_load_config(actual: dict, *, keys=ARM_QUANT_KEYS) -> dict:
    """The load actually performed still IS the arm's NF4 4-bit config (D39/D56).

    Guards the R3-2q-a `torch_dtype` -> `dtype` kwarg migration: a rename that silently changed the
    resolved dtype or the quantization block would re-open the load-config confound D39 closed.
    `actual` is derive_load_config's output — the MODEL's self-report, not the request."""
    bad = {k: (R3_ARM_LOAD_CONFIG[k], actual.get(k)) for k in keys
           if actual.get(k) != R3_ARM_LOAD_CONFIG[k]}
    if bad:
        raise SystemExit(
            f"ARM LOAD CONFIG DRIFT (key: (expected, actual)) {bad} — the model did not load under "
            "R3_ARM_LOAD_CONFIG's NF4 4-bit / double_quant=False block. Refusing to generate: this "
            "is exactly the cross-load-config comparison D39 forbids.")
    return dict(actual)


def _load_base(load_config=None):
    """Load the BASE model on the single visible T4 (no adapter), EXACTLY as `load_config`
    describes, and RETURN the config derived from the loaded model (derive_load_config) so the
    artifact records what the model actually reported, not the request (the R3-2d/D38/D54 lesson).
    Returns (model, tokenizer, actual_load_config)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    cfg = dict(load_config or LOAD_CONFIG)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=cfg["revision"])
    dtype = getattr(torch, cfg["dtype"])
    # Honor the RECORDED device_map so the artifact can never claim a placement it did not run under
    # (R3-2j): the 4-bit arm pins to one T4 ("{'': 0}"), but fp16 unquantized 7B does not fit one T4
    # and R1c loaded it device_map="auto" (sft/kaggle_sample.py:37; grade_r2f.R1C_LOAD_CONFIG) to
    # shard across both. "{'': 0}" is the only dict form we record; anything else ("auto"/"balanced")
    # is a transformers placement string and passes straight through.
    device_map = {"": 0} if cfg["device_map"] == "{'': 0}" else cfg["device_map"]
    # R3-2q-a: `dtype=` — transformers deprecated `torch_dtype=` and warned on the R3-2p screen run.
    # The kwarg RENAME must not become a load change: assert_arm_load_config() re-asserts the NF4 /
    # double_quant=False block against R3_ARM_LOAD_CONFIG from the model's OWN report after loading,
    # so a silent dtype/quant shift here cannot re-open the D39 confound.
    kw = {"dtype": dtype, "device_map": device_map, "revision": cfg["revision"]}
    if cfg["load_in_4bit"]:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg["quant_type"],
            bnb_4bit_use_double_quant=cfg["double_quant"],
            bnb_4bit_compute_dtype=getattr(torch, cfg["compute_dtype"]))
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **kw)
    model.eval()
    actual = derive_load_config(model, device_map=cfg["device_map"], revision=cfg["revision"])
    print(f"[load] requested={json.dumps(cfg)} actual={json.dumps(actual)}", flush=True)
    return model, tok, actual


def _meta_path(candidates_path) -> str:
    """Sidecar run-config path for a candidates file: <stem>.meta.json (r3_candidates.meta.json)."""
    p = pathlib.Path(candidates_path)
    return str(p.with_name(p.name.split(".")[0] + ".meta.json"))


def _write_meta(candidates_path, *, shard=None, load_config=None) -> dict:
    """Write the single run-config record for this artifact: the SAMPLED decode params AND the
    load config. validate_candidates asserts this equals the imported constants and is NOT the
    R1c greedy eval config — the decode/load contract the per-row schema cannot carry."""
    meta = {
        "unit": KERNEL_UNIT, "script": "kernel_r3.py", "base_model": BASE_MODEL, "k": K,
        "sampling_decode": R3_SAMPLING_DECODE, "eval_decode_untouched": R3_EVAL_DECODE,
        "load_config": dict(load_config or LOAD_CONFIG), "shard": shard,
    }
    pathlib.Path(_meta_path(candidates_path)).write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


# --- sharding (pure, host-testable — no torch) -------------------------------

def _parse_shard(spec):
    """'i/N' -> (i, N) with 0 <= i < N and N >= 1; None/'' -> None. Raises ValueError otherwise."""
    if not spec:
        return None
    try:
        i_s, n_s = spec.split("/")
        i, n = int(i_s), int(n_s)
    except ValueError:
        raise ValueError(f"bad SHARD {spec!r}: expected 'i/N' (e.g. 0/4)") from None
    if not (n >= 1 and 0 <= i < n):
        raise ValueError(f"bad SHARD {spec!r}: need N>=1 and 0<=i<N")
    return (i, n)


def _shard_pool(pool, shard):
    """Restrict `pool` to shard (i, N): partition by INDEX over prompt_ids sorted
    LEXICOGRAPHICALLY (ascending str sort); prompt at sorted-index k -> shard (k % N).
    Content-preserving by construction — seeds are position-independent (_candidate_seed)."""
    if shard is None:
        return list(pool)
    i, n = shard
    order = sorted({p["task_id"] for p in pool})
    keep = {pid for k, pid in enumerate(order) if k % n == i}
    return [p for p in pool if p["task_id"] in keep]


# --- runtime budget guard (pure, host-testable — no torch) -------------------

def _budget_probe(elapsed_s, done, total, *, batch=1, budget_hours=GEN_BUDGET_HOURS,
                  safety_factor=PROBE_SAFETY_FACTOR):
    """Project THIS session's full wall time from the first `done` completions, CONSERVATIVELY:
    the early completions run faster than the realized mean, so the projection uses
    observed * safety_factor (D52). Returns (line, ok); ok is False when the ADJUSTED projection
    exceeds the budget."""
    s_per = elapsed_s / done if done else float("inf")
    adjusted = s_per * safety_factor
    projected_h = adjusted * total / 3600.0
    ok = projected_h <= budget_hours
    line = (f"[budget] observed={s_per:.1f}s/cand adjusted={adjusted:.1f}s/cand "
            f"factor={safety_factor:.1f} batch={batch} projected_total={projected_h:.1f}h "
            f"budget={budget_hours:.1f}h verdict={'OK' if ok else 'ABORT'}")
    return line, ok


def _abort_remediation(total, n_shards):
    """Exact operator commands to split the pool into n_shards Kaggle sessions and merge."""
    parts = " ".join(f"r3_candidates.part{i}of{n_shards}.jsonl" for i in range(n_shards))
    sessions = "\n".join(
        f"  SHARD={i}/{n_shards} PUSH=1 bash sft/kaggle/build_and_push.sh   "
        f"# Kaggle session {i + 1}/{n_shards} -> r3_candidates.part{i}of{n_shards}.jsonl"
        for i in range(n_shards))
    return (
        f"REMEDIATION: do NOT run all {total} candidates in one session. Shard the pool into "
        f"{n_shards} sessions and merge:\n{sessions}\n"
        f"  # then, offline (host): python -m sft.pref.merge_candidates --parts {parts} "
        f"--out sft/data/r3_candidates.jsonl\n"
        f"  #   validate: python -m sft.pref.validate_candidates --candidates "
        f"sft/data/r3_candidates.jsonl --pool sft/data/r3_prompt_pool.jsonl --strict --out "
        f"sft/data/r3_candidates.validate.json")


def _budget_or_abort(elapsed_s, done, total, *, batch=1):
    """Print the [budget] projection line; raise SystemExit (non-zero) with remediation if the
    projected full-session wall time exceeds GEN_BUDGET_HOURS. Host-testable (no model)."""
    line, ok = _budget_probe(elapsed_s, done, total, batch=batch)
    print(line, flush=True)
    if not ok:
        s_per = elapsed_s / done if done else float("inf")
        projected_h = s_per * PROBE_SAFETY_FACTOR * total / 3600.0   # shard on the CONSERVATIVE h
        n_shards = max(2, math.ceil(projected_h / GEN_BUDGET_HOURS))
        raise SystemExit(line + "\n" + _abort_remediation(total, n_shards))
    return line


# --- incremental, resumable candidate generation -----------------------------

def _load_done(out_path):
    """(prompt_id, candidate_idx) pairs already present in a partial output file (resume
    support). Tolerates a truncated final line from a killed session."""
    done = set()
    if not os.path.exists(out_path):
        return done
    with open(out_path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue   # trailing partial line from a kill — ignored, will be regenerated
            done.add((r["prompt_id"], r["candidate_idx"]))
    return done


def _generate_to_file(model, tok, pool, out_path, *, total_candidates, batch=1, smoke=False):
    """k=8 SAMPLED completions per prompt, APPENDED + FLUSHED as produced (killed session =>
    valid partial JSONL; re-run resumes). Runs the throughput probe after PROBE_CANDIDATES
    completions and ABORTS if this session would blow the budget. Returns rows produced."""
    import torch
    done = _load_done(out_path)
    t0 = time.monotonic()
    produced = 0
    probed = False
    total_prompts = len(pool)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        for pi, p in enumerate(pool, 1):
            todo = [idx for idx in range(K) if (p["task_id"], idx) not in done]
            if todo:
                enc = tok(_render(tok, p["prompt"]), return_tensors="pt").to(model.device)
                for idx in todo:
                    seed = _candidate_seed(idx)
                    torch.manual_seed(seed)
                    out = model.generate(
                        **enc, do_sample=True, temperature=R3_SAMPLING_DECODE["temperature"],
                        top_p=R3_SAMPLING_DECODE["top_p"], max_new_tokens=GEN_MAX_NEW_TOKENS,
                        pad_token_id=tok.eos_token_id)
                    text = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    row = {"prompt_id": p["task_id"], "candidate_idx": idx,
                           "seed": seed, "completion": text}
                    if smoke:               # a probe must never validate as candidates (R3-2f)
                        row[SMOKE_FIELD] = True
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    produced += 1
                    if not probed and produced >= PROBE_CANDIDATES:
                        # writes nothing further on ABORT (SystemExit) — the flushed probe rows
                        # remain as valid partial JSONL; the operator switches to the sharded path.
                        _budget_or_abort(time.monotonic() - t0, produced, total_candidates,
                                         batch=batch)
                        probed = True
            if pi % PROGRESS_EVERY == 0:
                el = time.monotonic() - t0
                eta = (el / produced) * (total_prompts - pi) * K if produced else 0.0
                print(f"[gen] {pi}/{total_prompts} prompts elapsed={el:.0f}s eta={eta:.0f}s",
                      flush=True)
    return produced


def _mean_token_loss(model, tok, texts) -> dict:
    """Mean per-token cross-entropy of the BASE model over each reference text (forward
    pass, teacher-forced). Averaged across texts; low loss => low-entropy corpus."""
    import torch
    losses = []
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=2048).input_ids.to(model.device)
            if ids.shape[1] < 2:
                continue
            out = model(ids, labels=ids)
            losses.append(float(out.loss))
    mean = sum(losses) / len(losses) if losses else None
    return {"n": len(losses), "mean_token_loss": mean}


def _base_loss_piggyback(model, tok, pool):
    """Base loss on 40 originals vs the 270 templated sequential answers (pool references)."""
    import random
    orig = [p for p in pool if p["source"] == "original" and p.get("reference")]
    seq = [p for p in pool if p["source"] == "templated_seq" and p.get("reference")]
    rng = random.Random(SAMPLING_SEED)
    orig_sample = rng.sample(orig, min(BASELOSS_N_ORIGINALS, len(orig)))
    block = {
        "note": "base-model mean token-level loss (forward passes only, NO training). Low "
                "loss on the templated sequential answers => R2f's 0.137 opening loss is a "
                "low-entropy-corpus effect, not new capability.",
        "originals": _mean_token_loss(model, tok, [p["reference"] for p in orig_sample]),
        "templated_sequential": _mean_token_loss(model, tok, [p["reference"] for p in seq]),
    }
    print(BASELOSS_BEGIN, flush=True)
    print(json.dumps(block), flush=True)
    print(BASELOSS_END, flush=True)
    return block


def main():
    print(f"[mode] SMOKE={SMOKE}", flush=True)   # identity already printed at module top
    # PREFLIGHT FIRST (reused verbatim) — hash-pinned payload before any pip/network/torch.
    # PINNED_MANIFEST_SHA is written into this kernel at push time: a stale-dataset/kernel
    # pairing (what cost the R2f session) becomes a loud abort instead of a silent run.
    DATASET, _pf = _preflight(pinned_manifest_sha=PINNED_MANIFEST_SHA)
    _hw_check()
    _pip_install_lock(DATASET)
    print("[pip] lock install done", flush=True)

    import torch
    sys.path.insert(0, DATASET)
    assert torch.cuda.is_available(), "no CUDA — Kaggle GPU accelerator not enabled"

    pool = _read_jsonl(f"{DATASET}/r3_prompt_pool.jsonl")
    shard = _parse_shard(SHARD)
    sub = _shard_pool(pool, shard)
    total_candidates = len(sub) * K   # THIS session's work; probe decides if IT fits the budget
    print(f"[shard] SHARD={SHARD} -> {len(sub)}/{len(pool)} prompts, "
          f"{total_candidates} candidates this session", flush=True)
    os.makedirs(WORKING, exist_ok=True)
    model, tok, load_cfg = _load_base()   # load_cfg = what the model ACTUALLY reported (derived)

    if SMOKE:
        # Exercise the probe on 2 prompts (== PROBE_CANDIDATES completions) but project the FULL
        # session so the operator sees the real [budget] verdict before committing.
        smoke_out = f"{WORKING}/r3_smoke_candidates.jsonl"   # never the real artifact's path
        produced = _generate_to_file(model, tok, sub[:2], smoke_out,
                                     total_candidates=total_candidates, smoke=True)
        _write_meta(smoke_out, shard=SHARD, load_config=load_cfg)
        assert produced, "smoke candidates empty"
        _base_loss_piggyback(model, tok, pool[:4])
        _dump_pip_freeze()
        print(f"R3 SMOKE done: {produced} candidates (2 prompts x k={K})")
        return

    out_name = (f"r3_candidates.part{shard[0]}of{shard[1]}.jsonl" if shard
                else "r3_candidates.jsonl")
    out_path = f"{WORKING}/{out_name}"
    produced = _generate_to_file(model, tok, sub, out_path, total_candidates=total_candidates)
    _write_meta(out_path, shard=SHARD, load_config=load_cfg)   # sampled decode + DERIVED load config
    print(f"[candidates] wrote {produced} new rows -> {out_name} "
          f"({len(sub)} prompts x k={K}); meta -> {os.path.basename(_meta_path(out_path))}",
          flush=True)

    # BASELOSS covers the WHOLE pool and is deterministic, so compute it ONCE: only the
    # unsharded run or shard 0 emits the block (parse it from that one session's log).
    if shard is None or shard[0] == 0:
        _base_loss_piggyback(model, tok, pool)   # the only other output: the BASELOSS block
    else:
        print(f"[baseloss] skipped on shard {shard[0]}/{shard[1]} — parse it from shard 0's log",
              flush=True)

    manifest = {"unit": KERNEL_UNIT, "base_model": BASE_MODEL, "k": K,
                "sampling_decode": R3_SAMPLING_DECODE, "eval_decode_untouched": R3_EVAL_DECODE,
                "load_config": load_cfg,   # DERIVED from the loaded model, not the declared dict
                "shard": SHARD, "output": out_name, "budget_hours": GEN_BUDGET_HOURS,
                "n_prompts_pool": len(pool), "n_prompts_session": len(sub),
                "n_candidates_session": produced, "no_training": True,
                "r2f_adapter_excluded": True}
    pathlib.Path(f"{WORKING}/r3_manifest.json").write_text(json.dumps(manifest, indent=2))
    _dump_pip_freeze()
    print(f"R3 kernel done: {out_name} + BASELOSS block written (no training)")


if __name__ == "__main__":
    main()
