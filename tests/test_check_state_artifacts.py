"""Guard regression: check_state must FAIL when STATE declares a path DONE but the file is
absent — the class of failure that let 'LEG A DONE -> r3_baseline_preds.jsonl' pass while the
artifact was never copied back. PENDING/NEXT paths are allowed to be absent."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_state", Path(__file__).resolve().parent.parent / "scripts" / "check_state.py")
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)


def test_missing_done_path_is_flagged(tmp_path):
    (tmp_path / "sft" / "data").mkdir(parents=True)
    (tmp_path / "sft" / "data" / "there.jsonl").write_text("x")  # exists
    t = ("- [DONE] Leg A landed -> sft/data/gone.jsonl and sft/data/there.jsonl\n"
         "- [pending] later -> sft/data/notyet.jsonl\n")
    missing = cs.missing_done_artifacts(t, tmp_path)
    assert missing == ["sft/data/gone.jsonl"]  # present one ok, pending one ignored


def test_all_done_paths_present_passes(tmp_path):
    (tmp_path / "a.json").write_text("x")
    assert cs.missing_done_artifacts("R3 DONE -> a.json\n", tmp_path) == []


if __name__ == "__main__":
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "ok.jsonl").write_text("x")
    assert cs.missing_done_artifacts("- [DONE] x -> sft/gone.jsonl\n", d) == ["sft/gone.jsonl"]
    assert cs.missing_done_artifacts("DONE -> ok.jsonl\n", d) == []
    print("check_state artifact guard: OK")
