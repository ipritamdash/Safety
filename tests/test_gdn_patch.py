import json
import sys
from types import SimpleNamespace

import pytest

from specdec_robustness import gdn_patch


def fixture_source():
    return ("def kernel():\n    if True:\n" + gdn_patch.OLD).encode()


def test_patch_is_scoped_and_syntax_checked():
    source = fixture_source()
    patched = gdn_patch.rewrite_gate(source)
    assert patched.replace(gdn_patch.NEW.encode(), gdn_patch.OLD.encode()) == source
    assert b"if IS_KDA or not DISABLE_STATE_UPDATE:" in patched
    with pytest.raises(ValueError, match="unmodified"):
        gdn_patch.rewrite_gate(patched)
    with pytest.raises(ValueError, match="exactly one"):
        gdn_patch.rewrite_gate(source + source)


def test_wrong_engine_cannot_be_patched(tmp_path):
    path = tmp_path / gdn_patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(fixture_source())
    with pytest.raises(ValueError, match="different or already modified"):
        gdn_patch.apply_alignment(tmp_path / "evidence", package_root=tmp_path)
    assert path.read_bytes() == fixture_source()


def test_patch_archives_original_and_rejects_second_application(tmp_path, monkeypatch):
    source = fixture_source()
    monkeypatch.setattr(gdn_patch, "ORIGINAL_BLOB", gdn_patch.git_blob(source))
    path = tmp_path / gdn_patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    evidence = tmp_path / "evidence"
    result = gdn_patch.apply_alignment(evidence, package_root=tmp_path)
    assert (evidence / "original.py").read_bytes() == source
    assert (evidence / "candidate.py").read_bytes() == path.read_bytes()
    assert json.loads((evidence / "patch.json").read_text()) == result
    assert result["target_decode_source_changed"] is False
    with pytest.raises(ValueError, match="already modified"):
        gdn_patch.apply_alignment(tmp_path / "second", package_root=tmp_path)


def test_already_imported_kernel_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, gdn_patch.MODULE, SimpleNamespace())
    with pytest.raises(ValueError, match="precede importing"):
        gdn_patch.apply_alignment(tmp_path / "evidence", package_root=tmp_path)


def test_module_imported_during_spec_lookup_is_rejected_before_writing(tmp_path, monkeypatch):
    source = fixture_source()
    monkeypatch.setattr(gdn_patch, "ORIGINAL_BLOB", gdn_patch.git_blob(source))
    path = tmp_path / gdn_patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    real_rewrite = gdn_patch.rewrite_gate

    def rewrite_and_import(data):
        sys.modules[gdn_patch.MODULE] = SimpleNamespace()
        return real_rewrite(data)

    monkeypatch.setattr(gdn_patch, "rewrite_gate", rewrite_and_import)
    try:
        with pytest.raises(ValueError, match="imported while locating"):
            gdn_patch.apply_alignment(tmp_path / "evidence", package_root=tmp_path)
    finally:
        sys.modules.pop(gdn_patch.MODULE, None)
    assert path.read_bytes() == source
