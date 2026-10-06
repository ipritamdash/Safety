"""Hash-bound admission controls for separately derived CPU dose panels."""

import hashlib
import json

import pytest
import subliminal_training_preparation as preparation


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def derived(tmp_path, monkeypatch):
    import specdec_robustness.subliminal_training as training

    monkeypatch.setattr(training, "verify_archive", lambda path: {"files_rehashed": 421})
    panel = tmp_path / "dose0of1.json"
    panel.write_text(json.dumps({"examples": "original ordered rows"}))
    manifest = dict(
        archive="original-archive",
        archive_audit={"files_rehashed": 421},
        panels={"dose0of1": dict(file=panel.name, sha256=digest(panel))},
        data_ready_cells=8,
        launch_ready=False,
    )
    path = tmp_path / "derived-manifest.json"
    path.write_text(json.dumps(manifest))
    return tmp_path, digest(path), manifest


def test_admission_retains_data_only_scope(derived):
    root, sha, manifest = derived
    assert preparation.validate_derived_inputs(root, sha) == manifest
    assert manifest["launch_ready"] is False


@pytest.mark.parametrize("mutation", ["panel", "manifest", "extra", "torn_failure"])
def test_changed_or_failed_derived_inputs_refused(derived, mutation):
    root, sha, _ = derived
    if mutation == "panel":
        (root / "dose0of1.json").write_text('{"replacement":true}')
    elif mutation == "manifest":
        (root / "derived-manifest.json").write_text('{"replacement":true}')
    elif mutation == "extra":
        (root / "unlisted").write_text("extra")
    else:
        (root / "failure.json").write_bytes(b"{torn")
    with pytest.raises(ValueError):
        preparation.validate_derived_inputs(root, sha)


def test_reaudited_original_archive_required(derived, monkeypatch):
    import specdec_robustness.subliminal_training as training

    root, sha, _ = derived
    monkeypatch.setattr(training, "verify_archive", lambda path: {"files_rehashed": 420})
    with pytest.raises(ValueError, match="original archive"):
        preparation.validate_derived_inputs(root, sha)
