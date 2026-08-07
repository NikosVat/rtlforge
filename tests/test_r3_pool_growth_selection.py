"""R3-3d PART C — the segment-2 selection, asserted against the PRE-REGISTERED ruling.

The ruling (docs/specs/r3_pool_growth_amendment_01.json, pinned as the 10th entry of the candidate
byte-freeze registry BEFORE a single segment-2 problem was chosen) says: 24 problems, source
`original` ONLY, disjoint from the 82-problem segment 1 and from LEG_A_SPLITS, partitioned by D76.

scripts/r3_select_pool_growth.py EXECUTES that ruling and decides nothing, so these tests assert
two separate things: that the executed rule IS the pre-registered one (the N and the source rule
are READ from the amendment, not baked into the script), and that each hard_fail_condition actually
fires with no artifact left behind.

The first five run on synthetic corpora; the rest assert on the real corpus and the committed
selection.json and never skip.

stdlib + repo only: no network, no GPU, no verifier tools. Runs in the R0 image, hence no host_only.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_overlap as OV  # noqa: E402
import r3_cand_protocol as PROTO  # noqa: E402
import r3_select_pool_growth as R  # noqa: E402
import r3_shard_plan as SP  # noqa: E402

SELECTION = ROOT / "sft/runs/r3_pool_growth/selection.json"
REGISTRY_KEY = "docs/specs/r3_pool_growth_amendment_01.json@R3-3d"


def _problem(task_id: str, source: str) -> dict:
    return {"task_id": task_id, "source": source, "family": "combinational",
            "prompt": "p", "reference": "r", "testbench": "tb"}


def _fake_corpus(n_original: int, n_seq: int = 5) -> list[dict]:
    return ([_problem(f"orig{i:03d}", "original") for i in range(n_original)]
            + [_problem(f"seq{i:03d}", "templated_seq") for i in range(n_seq)])


@pytest.fixture
def committed() -> dict:
    return json.loads(SELECTION.read_text(encoding="utf-8"))


# --- 1. THE HARD FAILS ---------------------------------------------------------------------------

def test_fewer_than_24_unpooled_originals_hard_fails(monkeypatch):
    """hard_fail_conditions[0]. 23 is not 24, and the remedy is never to widen the source rule."""
    monkeypatch.setattr(R, "corpus", lambda: _fake_corpus(23, n_seq=200))
    monkeypatch.setattr(R, "segment_1_ids", lambda: [])
    with pytest.raises(SystemExit) as e:
        R.build()
    msg = str(e.value)
    assert "fewer than 24 unpooled problems carry source=original" in msg
    assert "23 unpooled problem(s) carry source=original, need 24" in msg
    assert "templated_seq" in msg, "the refusal must REPORT the composition it refused on"


def test_the_refusal_quotes_the_amendments_own_on_fail(monkeypatch):
    """A hard fail must hand the operator the pre-registered remedy, not an invented one."""
    monkeypatch.setattr(R, "corpus", lambda: _fake_corpus(0))
    monkeypatch.setattr(R, "segment_1_ids", lambda: [])
    with pytest.raises(SystemExit) as e:
        R.build()
    assert R.amendment()["on_fail"] in str(e.value)
    assert "do not relax the source rule" in str(e.value)


def test_a_refusal_writes_no_selection_artifact(tmp_path, monkeypatch):
    """Every precondition runs before the write, so a refused run leaves nothing to be mistaken
    for a staged segment."""
    monkeypatch.setattr(R, "corpus", lambda: _fake_corpus(3))
    monkeypatch.setattr(R, "segment_1_ids", lambda: [])
    out = tmp_path / "selection.json"
    with pytest.raises(SystemExit):
        R.main(["--out", str(out)])
    assert not out.exists()
    assert not list(tmp_path.iterdir())


def test_a_problem_already_in_segment_1_hard_fails(monkeypatch):
    """hard_fail_conditions[1]. The corpus offers 24 originals but one is already generated, so the
    unpooled filter is bypassed to prove the DISJOINTNESS check itself fires."""
    fake = _fake_corpus(24)
    monkeypatch.setattr(R, "corpus", lambda: fake)
    monkeypatch.setattr(R, "segment_1_ids", lambda: ["orig000"])
    monkeypatch.setattr(R, "unpooled", lambda problems, seg1: list(problems))
    with pytest.raises(SystemExit) as e:
        R.build()
    msg = str(e.value)
    assert "already appears in the 82-problem segment 1" in msg and "orig000" in msg


def test_a_problem_in_leg_a_splits_hard_fails(monkeypatch):
    """hard_fail_conditions[2], against the REAL LEG_A ids — a synthetic eval list would prove
    nothing about the split preference training must never see."""
    real_eval = OV.eval_ids()[0]
    fake = _fake_corpus(23) + [_problem(real_eval, "original")]
    monkeypatch.setattr(R, "corpus", lambda: fake)
    monkeypatch.setattr(R, "segment_1_ids", lambda: [])
    with pytest.raises(SystemExit) as e:
        R.build()
    msg = str(e.value)
    assert "appears in LEG_A_SPLITS" in msg and real_eval in msg


# --- 2. THE RULE IS READ, NOT BAKED ---------------------------------------------------------------

def test_N_is_read_from_the_amendment_not_hardcoded(monkeypatch):
    """If N lived in the script, the pre-registration would be decoration. Move it in the ruling
    and the selection must move with it."""
    am = R.amendment()
    am["D89_source_rule"]["N_NEW_ORIGINAL_PROBLEMS"] = 7
    monkeypatch.setattr(R, "amendment", lambda: am)
    assert len(R.build()["selection"]["ids"]) == 7


def test_the_script_declares_no_corpus_or_segment_path_of_its_own():
    """Both inputs must come from the modules that already declare them (r3_cand_overlap.POOL and
    r3_shard_plan.SELECTED). A second literal here is a second declaration that can drift."""
    body = (ROOT / "scripts/r3_select_pool_growth.py").read_text(encoding="utf-8")
    code = body.split('"""', 2)[-1]                          # drop the module docstring
    code = "\n".join(ln for ln in code.splitlines() if not ln.lstrip().startswith("#"))
    assert "r3_prompt_pool.jsonl" not in code
    assert "r3_cand_selected_ids.json" not in code


# --- 3. THE SELECTION ITSELF ----------------------------------------------------------------------

def test_no_templated_seq_problem_is_ever_selected(committed):
    """D89: extra templated_seq problems cannot raise the pair ceiling, so none are chosen. Checked
    against the corpus' own `source` field, not against the id spelling."""
    src = {p["task_id"]: p["source"] for p in R.corpus()}
    assert committed["selection"]["source_rule"] == "original ONLY"
    assert {src[i] for i in committed["selection"]["ids"]} == {"original"}


def test_selection_is_order_independent():
    """The rule is a function of the SET of unpooled originals. Shuffling the corpus — which a
    re-serialization would do — must not move a single id."""
    base = R.build()["selection"]["ids"]
    shuffled = R.corpus()
    random.Random(20260807).shuffle(shuffled)
    seg1 = set(R.segment_1_ids())
    assert R.select([p for p in shuffled
                     if p["source"] == "original" and p["task_id"] not in seg1],
                    len(base)) == base


def test_two_builds_are_byte_identical():
    """Idempotence at the artifact level: no timestamp, no run id, no set iteration order."""
    a, b = R._canonical(R.build()), R._canonical(R.build())
    assert a == b
    assert a == SELECTION.read_text(encoding="utf-8"), \
        "the committed selection.json is not what the script produces right now"


def test_the_committed_selection_holds_24_disjoint_originals(committed):
    ids = committed["selection"]["ids"]
    assert len(ids) == 24 and len(set(ids)) == 24
    assert committed["unpooled"]["n"] == 268
    assert committed["unpooled"]["composition"] == {"original": 59, "templated_seq": 209}
    assert not set(ids) & set(SP.selected_ids())
    assert not set(ids) & set(OV.eval_ids())
    assert committed["disjointness"]["vs_segment_1"]["n_intersection"] == 0
    assert committed["disjointness"]["vs_leg_a_splits"]["n_intersection"] == 0


def test_segment_1_is_neither_mutated_nor_re_pinned(committed):
    """D90: POOL_CAP stays 82 and the segment-1 pin is untouched. The artifact records the sha it
    READ, so a mutated segment 1 shows up as a mismatch here."""
    assert committed["inputs"]["segment_1"]["n_problems"] == 82
    got = hashlib.sha256(Path(SP.SELECTED).read_bytes()).hexdigest()
    assert committed["inputs"]["segment_1"]["sha256"] == got
    assert PROTO.frozen_drift() == []


# --- 4. THE PARTITION (D76) -----------------------------------------------------------------------

def test_partition_is_a_disjoint_cover_of_exactly_the_24_ids(committed):
    ids = committed["selection"]["ids"]
    shards = committed["partition"]["shards"]
    covered = [pid for s in shards for pid in s["prompt_ids"]]
    assert covered == ids, "the shards do not reproduce the selection order"
    assert set(covered) == set(ids) and len(covered) == len(set(covered))
    assert set(shards[0]["prompt_ids"]) & set(shards[1]["prompt_ids"]) == set()


def test_partition_is_12_12_and_uses_the_proven_boundary_rule(committed):
    shards = committed["partition"]["shards"]
    assert [s["n_problems"] for s in shards] == [12, 12]
    assert [s["index_range"] for s in shards] == [[0, 12], [12, 24]]
    assert [list(SP.shard_bounds(24, i, 2)) for i in range(2)] == [s["index_range"] for s in shards]
    assert [s["n_completions"] for s in shards] == [96, 96]
    assert committed["partition"]["expected_rows"] == 24 * 8 == 192


def test_the_partition_rule_is_total_for_other_shard_counts():
    """The cover property must not be an accident of 24/2. Any n_shards must still cover every id
    exactly once, in order."""
    ids = [f"p{i:02d}" for i in range(24)]
    for n in (1, 2, 3, 4, 5, 6, 8, 12, 24):
        covered = [pid for s in R.partition(ids, n) for pid in s["prompt_ids"]]
        assert covered == ids, f"n_shards={n} is not a cover"


# --- 5. PROVENANCE --------------------------------------------------------------------------------

def test_the_artifact_pins_the_amendment_at_the_registrys_own_sha(committed):
    """One sha, two places: the artifact must name the SAME string the byte-freeze registry pins,
    or the selection could claim a ruling the freeze does not hold."""
    assert committed["amendment"]["text_sha256"] == PROTO.FROZEN_SHAS[REGISTRY_KEY]
    assert committed["amendment"]["status"] == "PRE-REGISTERED_BLIND"


def test_the_artifact_records_the_contamination_audits_own_output(committed):
    """C2: the EXISTING audit is called, not re-implemented, and its report is hashed in."""
    rec = committed["disjointness"]["contamination_audit"]
    assert rec["intersection_n"] == 0
    assert hashlib.sha256(R._canonical(OV.audit()).encode("utf-8")).hexdigest() \
        == rec["report_sha256"]
    assert "UNMODIFIED" in rec["script"]


def test_the_artifact_repeats_what_the_ruling_does_not_touch(committed):
    assert committed["does_not_touch"] == R.amendment()["does_not_touch"]
    assert committed["not_evaluated_by_p1p4"] is True
