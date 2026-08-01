"""R3-2h — the bootstrap must resolve the SAME payload path shape _preflight already resolves.

kernel_r2f._preflight finds the dataset by a RECURSIVE glob (`{input_root}/**/requirements-train.txt`
then dirname), so it already handles the real Kaggle mount /kaggle/input/datasets/<owner>/<slug>.
The bootstrap globbed only the shallow /kaggle/input/<slug> and reported matches=[]. These drive the
REAL _bootstrap_payload of EVERY entrypoint over tmp trees of both shapes. A root is valid only if
payload_manifest.json sits DIRECTLY under it (content, not a slug-shaped empty dir); nested wins.

Parametrized over every entrypoint that has a bootstrap so one kernel cannot drift from another.
"""
import importlib
import sys

import pytest

# entrypoints that carry a bootstrap (kernel_r2f is imported BY these and has none of its own)
ENTRYPOINTS = ["sft.kaggle.kernel_r3", "sft.kaggle.kernel_r3_baseline"]


class _NoSft:
    """Stub importlib so the bootstrap takes the Kaggle glob branch (on the host `sft` imports)."""
    class util:
        @staticmethod
        def find_spec(name):
            return None


@pytest.fixture(params=ENTRYPOINTS)
def kernel(request, monkeypatch):
    mod = importlib.import_module(request.param)
    monkeypatch.setattr(mod, "importlib", _NoSft)      # force the Kaggle glob branch
    monkeypatch.setattr(sys, "path", list(sys.path))   # sys.path.insert(0, ...) is throwaway
    return mod


def _mk_root(d):
    """A VALID payload root: a dir with payload_manifest.json directly under it."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "sft").mkdir(exist_ok=True)
    (d / "payload_manifest.json").write_bytes(b'{"files": [], "scalars": {}}')
    return d


def test_nested_shape_resolves(kernel, tmp_path):
    # (a) datasets/<owner>/<slug>/payload_manifest.json  -> resolves to that path
    d = _mk_root(tmp_path / "datasets" / "nvatopoulos" / kernel.PAYLOAD_SLUG)
    assert kernel._bootstrap_payload(input_root=str(tmp_path)) == str(d)
    assert sys.path[0] == str(d)


def test_shallow_shape_resolves(kernel, tmp_path):
    # (b) <slug>/payload_manifest.json  -> resolves
    d = _mk_root(tmp_path / kernel.PAYLOAD_SLUG)
    assert kernel._bootstrap_payload(input_root=str(tmp_path)) == str(d)
    assert sys.path[0] == str(d)


def test_slug_dir_without_manifest_is_not_a_match(kernel, tmp_path):
    # (c) a dir NAMED <slug> but with no payload_manifest.json is NOT a false match
    (tmp_path / kernel.PAYLOAD_SLUG / "sft").mkdir(parents=True)   # slug-shaped, no manifest
    with pytest.raises(RuntimeError, match=r"payload root not found"):
        kernel._bootstrap_payload(input_root=str(tmp_path))


def test_neither_present_names_slug_and_lists_depth3(kernel, tmp_path):
    # (d) neither shape present -> RuntimeError whose message contains the slug AND a depth-3 listing
    (tmp_path / "datasets" / "someowner" / "DECOYDIR").mkdir(parents=True)   # depth 3 marker
    with pytest.raises(RuntimeError) as ei:
        kernel._bootstrap_payload(input_root=str(tmp_path))
    msg = str(ei.value)
    assert kernel.PAYLOAD_SLUG in msg
    assert "DECOYDIR" in msg      # the listing actually walked to depth 3


def test_prefix_sibling_old_is_not_a_match(kernel, tmp_path):
    # (f) a sibling '<slug>-old' WITH a valid payload_manifest.json, alongside the correct
    # '<slug>', must NOT be caught by the glob -> resolves to '<slug>', no ambiguity.
    # Regression: a trailing '*' ('datasets/*/<slug>*', '<slug>*') turned the exact match
    # into a prefix match, so '<slug>-old' (and '<slug>-v2', ...) counted as a second root.
    real = _mk_root(tmp_path / "datasets" / "owner_a" / kernel.PAYLOAD_SLUG)
    _mk_root(tmp_path / "datasets" / "owner_a" / (kernel.PAYLOAD_SLUG + "-old"))  # nested decoy
    _mk_root(tmp_path / (kernel.PAYLOAD_SLUG + "-old"))                            # shallow decoy
    assert kernel._bootstrap_payload(input_root=str(tmp_path)) == str(real)
    assert sys.path[0] == str(real)


def test_two_distinct_valid_roots_refuse(kernel, tmp_path):
    # (e) two distinct valid roots -> RuntimeError; never silently pick one
    _mk_root(tmp_path / "datasets" / "owner_a" / kernel.PAYLOAD_SLUG)
    _mk_root(tmp_path / kernel.PAYLOAD_SLUG)          # a second, distinct real root
    with pytest.raises(RuntimeError, match=r">1 distinct payload root"):
        kernel._bootstrap_payload(input_root=str(tmp_path))
