"""R3-2e — run the REAL generation entry point (kernel_r3._generate_to_file), not a mirror of it.

WHY THIS EXISTS: test_r3_seed_determinism asserts things about `_candidate_seed` and a `_seed_map`
helper that MIRRORS the writer. A mirror cannot catch the writer drifting away from it, and it
cannot see whether the RNG is actually reseeded in the right place relative to generate(). This
file drives `_generate_to_file` itself and asserts on the bytes it writes.

WHAT IS FAKED, AND WHY THAT IS HONEST: the offline gate image (rtlforge-verifier:r0) has no torch
and no model weights — by design, it is hermetic (--network none, no download). So `torch` is
injected as a stub whose `manual_seed` seeds the RNG the stub model's sampler draws from, and the
model/tokenizer are stubs. What that leaves under test is exactly the thing the kernel owns and
the thing R3-2e questioned: WHEN the RNG is seeded relative to the generate() call, and therefore
whether a candidate's bytes depend on its position in the run. It does not test torch's sampler.

SEED SEMANTICS (verified against the code, R3-2e STEP 1, CASE A): kernel_r3.py:294 issues ONE
generate() call per candidate with no num_return_sequences and a batch of one prompt, and
kernel_r3.py:292-293 seeds `torch.manual_seed(_candidate_seed(idx))` immediately before it. Per-
candidate seeds are therefore honored, and the `seed` field on every row is a real guarantee.
If that ever becomes one batched k-candidate call, these tests fail — which is the point.
"""
import json
import random
import sys
from pathlib import Path

import pytest

import sft.pref.validate_candidates as vc
from sft.kaggle import kernel_r3 as kr

FIX = Path(__file__).parent / "fixtures" / "r3"
GOLDEN = FIX / "candidates_good.jsonl"
GOLDEN_META = FIX / "candidates_good.meta.json"

POOL = [
    {"task_id": "and2", "prompt": "two-input AND"},
    {"task_id": "cnt4", "prompt": "4-bit counter"},
    {"task_id": "mux2", "prompt": "2:1 mux"},
]
TARGET = "cnt4"   # the prompt whose bytes must not care where it was generated


class _FakeTorch:
    """Stand-in for the torch module: only `manual_seed` and the RNG stream the stub sampler
    consumes. One instance per run == one fresh process, so RNG state never leaks between runs."""

    def __init__(self):
        self.rng = random.Random()

    def manual_seed(self, seed):
        self.rng.seed(seed)


class _Mat(list):
    """Minimal tensor stand-in: rows of token ids, with the .shape the kernel slices with."""

    @property
    def shape(self):
        return (len(self), len(self[0]) if self else 0)


class _Enc(dict):
    def to(self, device):   # the kernel calls .to(model.device)
        return self


class _StubTok:
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert tokenize is False and add_generation_prompt is True
        return "U:" + messages[0]["content"]

    def __call__(self, text, return_tensors="pt"):
        return _Enc(input_ids=_Mat([[ord(c) % 251 for c in text]]))

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + (i % 26)) for i in ids)


class _StubModel:
    """Sampling depends on the prompt AND on the RNG state — exactly the two things real sampling
    depends on. If the kernel stopped reseeding per candidate, a prompt's output would depend on
    how many candidates preceded it, and the position assertions below would fail."""

    device = "cpu"

    def __init__(self, torch_mod):
        self._t = torch_mod

    def generate(self, input_ids=None, *, do_sample, temperature, top_p, max_new_tokens,
                 pad_token_id):
        assert do_sample is True and pad_token_id == _StubTok.eos_token_id
        assert (temperature, top_p) == (kr.R3_SAMPLING_DECODE["temperature"],
                                        kr.R3_SAMPLING_DECODE["top_p"])
        assert max_new_tokens == kr.GEN_MAX_NEW_TOKENS
        prompt = list(input_ids[0])
        new = [(t + self._t.rng.randrange(251)) % 251 for t in prompt[:12]]
        return _Mat([prompt + new])


def _generate(tmp_path, monkeypatch, pool, name):
    """Drive the real writer over `pool`; return {(prompt_id, candidate_idx): completion}."""
    fake = _FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", fake)
    out = tmp_path / name
    kr._generate_to_file(_StubModel(fake), _StubTok(), pool, str(out),
                         total_candidates=len(pool) * kr.K)
    return {(r["prompt_id"], r["candidate_idx"]): r["completion"]
            for r in kr._read_jsonl(out)}


@pytest.fixture
def k2(monkeypatch):
    """k=2 keeps the test tiny; the kernel reads K globally in _generate_to_file."""
    monkeypatch.setattr(kr, "K", 2)


# --- STEP 1: position independence, asserted on the REAL writer's bytes -------

def test_candidate_bytes_identical_alone_first_last_and_sharded(tmp_path, monkeypatch, k2):
    alone = _generate(tmp_path, monkeypatch, [p for p in POOL if p["task_id"] == TARGET],
                      "alone.jsonl")
    first = _generate(tmp_path, monkeypatch,
                      sorted(POOL, key=lambda p: p["task_id"] != TARGET), "first.jsonl")
    last = _generate(tmp_path, monkeypatch,
                     sorted(POOL, key=lambda p: p["task_id"] == TARGET), "last.jsonl")
    sharded = {}
    for i in range(2):
        sharded.update(_generate(tmp_path, monkeypatch, kr._shard_pool(POOL, (i, 2)),
                                 f"shard{i}.jsonl"))

    assert first.keys() == last.keys() == sharded.keys() == {
        (p["task_id"], idx) for p in POOL for idx in range(kr.K)}
    assert first == last, "a candidate's bytes changed with its prompt's position in the run"
    assert first == sharded, "sharding changed a candidate's bytes"
    for key, text in alone.items():
        assert text == first[key], f"{key} generated alone differs from {key} in a multi-prompt run"


def test_shard_boundary_never_splits_a_prompts_candidates(tmp_path, monkeypatch, k2):
    """A shard owns whole prompts or none of them — the property that lets two sessions be merged.
    (kernel_r3._shard_pool partitions by prompt_id, so this holds by construction; assert it, since
    a batched-generation rewrite would make a split boundary silently corrupting.)"""
    parts = [_generate(tmp_path, monkeypatch, kr._shard_pool(POOL, (i, 2)), f"b{i}.jsonl")
             for i in range(2)]
    for part in parts:
        for pid in {p for p, _ in part}:
            assert {idx for p, idx in part if p == pid} == set(range(kr.K)), \
                f"shard holds a partial candidate set for {pid}"
    assert not (set(parts[0]) & set(parts[1])), "shards overlap"


# --- STEP 3: the writer's own record must satisfy the validator AND the fixture ---

def test_writer_output_matches_validator_and_golden_fixture(tmp_path, monkeypatch):
    """Built with kernel_r3's OWN writers (_generate_to_file + _write_meta), not re-implemented:
    if the writer gains, loses, or renames a field, the committed fixture stops matching here."""
    fake = _FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", fake)
    out = tmp_path / "r3_candidates.jsonl"
    kr._generate_to_file(_StubModel(fake), _StubTok(), POOL[:1], str(out),
                         total_candidates=kr.K)
    kr._write_meta(str(out), shard=None)

    rows = kr._read_jsonl(out)
    assert len(rows) == kr.K
    golden_fields = {frozenset(r) for r in kr._read_jsonl(GOLDEN)}
    assert {frozenset(r) for r in rows} == golden_fields, \
        "candidate record fields drifted from tests/fixtures/r3/candidates_good.jsonl"

    meta = json.loads(Path(kr._meta_path(str(out))).read_text(encoding="utf-8"))
    assert set(meta) == set(json.loads(GOLDEN_META.read_text(encoding="utf-8"))), \
        "run-config sidecar fields drifted from tests/fixtures/r3/candidates_good.meta.json"

    rep = vc.structural(str(out))   # finds the sidecar via kernel_r3._meta_path
    assert rep.ok, rep.errors
    assert rep.diagnostics["run_config"]["present"] is True
