"""R3-2a — the BASELOSS stdout parser (sft/kaggle/parse_baseloss). MACHINERY only: fixtures are
pasted-log stubs under tests/fixtures/r3/, not real measurements. Part of the offline docker gate.
"""
from pathlib import Path

import sft.kaggle.parse_baseloss as pb

FIX = Path(__file__).parent / "fixtures" / "r3"


def _cli(tmp_path, capsys, stdout_name):
    code = pb.main(["--stdout", str(FIX / stdout_name), "--out", str(tmp_path / "bl.json")])
    cap = capsys.readouterr()
    return code, cap.out + cap.err


def test_good_block_parses(tmp_path, capsys):
    code, out = _cli(tmp_path, capsys, "baseloss_good.txt")
    assert code == 0 and "BASELOSS parsed" in out
    assert (tmp_path / "bl.json").exists()


def test_missing_end_sentinel_fails(tmp_path, capsys):
    code, out = _cli(tmp_path, capsys, "baseloss_missing_end.txt")
    assert code == 1 and "END" in out and "sentinel" in out


def test_missing_key_fails(tmp_path, capsys):
    code, out = _cli(tmp_path, capsys, "baseloss_missing_key.txt")
    assert code == 1 and "missing key" in out


def test_missing_begin_sentinel_fails(tmp_path, capsys):
    plain = tmp_path / "plain.txt"
    plain.write_text("no sentinels here\n", encoding="utf-8")
    code = pb.main(["--stdout", str(plain), "--out", str(tmp_path / "bl.json")])
    cap = capsys.readouterr()
    assert code == 1 and "BEGIN" in (cap.out + cap.err)


def test_wrong_kernel_r2f_log_rejected(tmp_path, capsys):
    # the exact failure this guard prevents: an R2f training log eyeballed as R3 output
    code, out = _cli(tmp_path, capsys, "baseloss_wrong_kernel_r2f.txt")
    assert code == 1 and "wrong kernel" in out and "TRAIN_LOG_BEGIN" in out


def test_report_byte_identical(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for out in (a, b):
        pb.main(["--stdout", str(FIX / "baseloss_good.txt"), "--out", str(out)])
    assert a.read_bytes() == b.read_bytes()
