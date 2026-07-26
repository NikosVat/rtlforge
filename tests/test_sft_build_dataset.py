"""Host tests for sft.build_dataset — injected grades, no docker.

The completion string's prefix (before '|') selects a precomputed grade, so tests
exercise the filter/dedup/contamination/cap/format logic without the verifier.
The real verifier path is covered by scripts/unit_gate.sh (--selfcheck in-container).
"""
from __future__ import annotations

import json

from sft.build_dataset import SYSTEM_PROMPT, _dump_train, build_dataset

GRADES = {
    "pass_synth":   dict(compiles=True, simulates=True, tests_passed=True,
                         synthesizes=True, latches_inferred=False),
    "pass_nosynth": dict(compiles=True, simulates=True, tests_passed=True,
                         synthesizes=False, latches_inferred=False),
    "fail":         dict(compiles=True, simulates=True, tests_passed=False,
                         synthesizes=True, latches_inferred=False),
    "latch":        dict(compiles=True, simulates=True, tests_passed=True,
                         synthesizes=True, latches_inferred=True),
}


def fake_grader(task, completion, timeout):
    return GRADES[completion.split("|", 1)[0]]


def raw(task_id, completion, prompt="spec", split="train", idx=0):
    return {"task_id": task_id, "prompt": prompt, "split": split,
            "sample_idx": idx, "completion": completion}


def manifests(tmp_path, heldout=(), public=()):
    def write(name, recs):
        p = tmp_path / name
        p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        return p
    ho = write("heldout.jsonl", [{"id": i, "prompt": pr} for i, pr in heldout])
    pub = write("public.jsonl", [{"id": i, "prompt": pr} for i, pr in public])
    return ho, pub


def build(tmp_path, recs, **kw):
    ho, pub = manifests(tmp_path, kw.pop("heldout", ()), kw.pop("public", ()))
    return build_dataset(recs, ho, pub, grader=fake_grader, **kw)


def test_only_passing_kept(tmp_path):
    rows, m = build(tmp_path, [raw("t1", "pass_synth|a"), raw("t2", "fail|b")])
    assert m["kept_after_cap"] == 1 and m["dropped_failing"] == 1
    assert rows[0]["messages"][2]["content"] == "pass_synth|a"


def test_latch_dropped_by_default_kept_with_flag(tmp_path):
    recs = [raw("t1", "latch|a")]
    _, m = build(tmp_path, recs)
    assert m["dropped_latch"] == 1 and m["kept_after_cap"] == 0
    rows, m2 = build(tmp_path, recs, allow_latch=True)
    assert m2["dropped_latch"] == 0 and m2["kept_after_cap"] == 1


def test_require_synth_filters_nosynth(tmp_path):
    recs = [raw("t1", "pass_nosynth|a")]
    _, m_off = build(tmp_path, recs)
    assert m_off["kept_after_cap"] == 1
    _, m_on = build(tmp_path, recs, require_synth=True)
    assert m_on["kept_after_cap"] == 0 and m_on["dropped_failing"] == 1


def test_dedup_collapses_identical(tmp_path):
    # same task_id + completion that differs only in whitespace -> one row
    recs = [raw("t1", "pass_synth|x   y"), raw("t1", "pass_synth|x y", idx=1)]
    rows, m = build(tmp_path, recs)
    assert m["deduped_removed"] == 1 and m["kept_after_cap"] == 1 and len(rows) == 1


def test_contamination_by_id_and_prompt(tmp_path):
    recs = [
        raw("clean", "pass_synth|a", prompt="unique clean spec"),
        raw("evilid", "pass_synth|b", prompt="whatever"),          # id in heldout
        raw("t3", "pass_synth|c", prompt="Public Spec  ONE"),      # prompt in public
    ]
    _, m = build(tmp_path, recs,
                 heldout=[("evilid", "held prompt")],
                 public=[("pubX", "public spec one")])  # normalized-match of t3's prompt
    assert m["dropped_contaminated"] == 2
    assert m["kept_after_cap"] == 1
    assert m["overlap_heldout"] == 0 and m["overlap_public"] == 0


def test_cap_and_deterministic_ranking(tmp_path):
    # one task, 3 distinct passing completions; cap=2 keeps synth-first then shortest
    recs = [
        raw("t1", "pass_nosynth|zz", idx=0),   # no synth -> ranked last
        raw("t1", "pass_synth|longer_body", idx=1),
        raw("t1", "pass_synth|s", idx=2),      # synth + shortest -> rank 0
    ]
    rows, m = build(tmp_path, recs, cap=2)
    assert m["kept_after_cap"] == 2
    kept = [r["messages"][2]["content"] for r in rows]
    assert kept == ["pass_synth|s", "pass_synth|longer_body"]  # shortest synth first


def test_idempotent_bytes(tmp_path):
    recs = [raw("t2", "pass_synth|b"), raw("t1", "pass_synth|a")]
    r1, _ = build(tmp_path, recs)
    r2, _ = build(tmp_path, recs)
    assert _dump_train(r1) == _dump_train(r2)
    # sorted by task_id
    assert [r["messages"][2]["content"] for r in r1] == ["pass_synth|a", "pass_synth|b"]


def test_chat_schema_exact(tmp_path):
    rows, _ = build(tmp_path, [raw("t1", "pass_synth|a", prompt="my spec")])
    msgs = rows[0]["messages"]
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant"]
    for m in msgs:
        assert set(m.keys()) == {"role", "content"}
    assert msgs[0]["content"] == SYSTEM_PROMPT
    assert msgs[1]["content"] == "my spec"
    assert msgs[2]["content"] == "pass_synth|a"
