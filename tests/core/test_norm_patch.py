"""Gated-norm rows-per-block alignment: source guards and rewrite scope."""

import sys
from pathlib import Path

import pytest

from specdec_robustness import norm_patch

PINNED = Path(
    "runs/upstream-engine/e00930c5489053f26d86b179cee0d087f846acbb/kernels/ops/attention/fla/"
    "layernorm_gated.py"
)


def fixture_source() -> bytes:
    return (
        "def calc_rows_per_block(M, device):\n"
        "    rows_per_block = 2\n" + norm_patch.OLD
    ).encode()


def test_rewrite_maps_two_rows_to_one_and_keeps_other_values():
    patched = norm_patch.rewrite_rows(fixture_source())
    namespace: dict = {"MAX_ROWS_PER_BLOCK": 4}
    exec(patched.decode().replace("rows_per_block = 2\n", "rows_per_block = M\n"), namespace)
    calc = namespace["calc_rows_per_block"]
    assert [calc(m, None) for m in (1, 2, 4)] == [1, 1, 4]
    with pytest.raises(ValueError, match="unmodified"):
        norm_patch.rewrite_rows(patched)


@pytest.mark.skipif(not PINNED.exists(), reason="pinned upstream copy not cached")
def test_patch_applies_to_pinned_source_and_refuses_second_application(tmp_path):
    data = PINNED.read_bytes()
    assert norm_patch.git_blob(data) == norm_patch.ORIGINAL_BLOB
    path = tmp_path / norm_patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    record = norm_patch.apply_norm_alignment(tmp_path / "evidence", package_root=tmp_path)
    assert record["target_decode_rows_per_block_changed"] is False
    assert b"if rows_per_block == 2:" in path.read_bytes()
    with pytest.raises(ValueError, match="already modified"):
        norm_patch.apply_norm_alignment(tmp_path / "second", package_root=tmp_path)


def test_patch_refuses_other_source_and_imported_module(tmp_path, monkeypatch):
    path = tmp_path / norm_patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(fixture_source())
    with pytest.raises(ValueError, match="different or already modified"):
        norm_patch.apply_norm_alignment(tmp_path / "evidence", package_root=tmp_path)
    assert path.read_bytes() == fixture_source()
    monkeypatch.setitem(sys.modules, norm_patch.MODULE, object())
    with pytest.raises(ValueError, match="precede importing"):
        norm_patch.apply_norm_alignment(tmp_path / "evidence2", package_root=tmp_path)
