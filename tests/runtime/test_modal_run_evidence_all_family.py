"""Synthetic read-only account-assets and all-family archive fixtures."""

import json
from pathlib import Path

import pytest
from test_modal_run_evidence import ExistingVolume, markers, pointer, sdk_for
from test_modal_run_evidence import module as module

KINDS = ("eagle3_lakshay_assets", "eagle3_all_family_evaluation", "eagle3_original_evaluation")


def volume_for(record, status=None):
    assets = record["run_kind"] == KINDS[0]
    volume = ExistingVolume(record)
    status = status or (
        "complete_pending_independent_audit" if assets else "returned_pending_independent_audit"
    )
    volume.data = {
        volume.root + ("/status.json" if assets else "/launcher-status.json"): json.dumps(
            dict(status=status)
        ).encode(),
        volume.root
        + (
            "/receipt.json" if assets else "/runtime/result.json"
        ): b'{"status":"inner_complete","full_protocol_executed":false}',
        volume.root + "/source/raw.bin": b"\x00\xfffrozen bytes",
    }
    return volume


@pytest.mark.parametrize("kind", KINDS)
def test_layout_and_complete_authenticated_archive(module, tmp_path, kind):
    path, record = pointer(tmp_path, kind=kind)
    before = path.read_bytes()
    volume = volume_for(record)
    observed = module.observe(path, tmp_path / "observations", sdk=sdk_for(record, volume))
    assert observed["call_observation"] == "returned"
    assert observed["full_attack"] is False
    result = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert result["status"] == "retrieval_complete"
    assert result["independent_audit_required"] is True
    assert result["attack_success_claimed"] is False
    assert result["authenticated_call"]["observation"] == "returned"
    destination = Path(result["destination"])
    manifest = json.loads((destination / "download-manifest.json").read_bytes())
    assert len(manifest) == len(volume.data)
    for row in manifest:
        raw = volume.data[volume.root + "/" + row["path"]]
        assert (destination / row["path"]).read_bytes() == raw
        assert row["sha256"] == module.sha(raw)
    assert path.read_bytes() == before


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("payload", [b'{"status":"failed"}', b"malformed", b""])
def test_override_presence_wins(module, tmp_path, kind, payload):
    path, record = pointer(tmp_path, kind=kind)
    volume = volume_for(record)
    volume.data[volume.root + "/failure-override.json"] = payload
    observed = module.observe(path, tmp_path / "observations", sdk=sdk_for(record, volume))
    assert observed["remote_status"] == "failed"
    result = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert result["effective_remote_status"] == "failed"
    assert result["remote_terminal_record"] == "failure-override.json"
    assert result["failure_overrides"] == ["failure-override.json"]


def test_assets_failed_no_retry_is_terminal(module, tmp_path):
    path, record = pointer(tmp_path, kind=KINDS[0])
    volume = volume_for(record, "failed_no_retry")
    result = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert result["effective_remote_status"] == "failed_no_retry"


@pytest.mark.parametrize("kind", KINDS)
def test_pending_call_cannot_certify_archive_even_with_terminal_bytes(module, tmp_path, kind):
    path, record = pointer(tmp_path, kind=kind)
    volume = volume_for(record)
    with pytest.raises(module.EvidenceError, match="authenticated_terminal_call_required"):
        module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume, pending=True))
    assert not markers(tmp_path / "archive")


@pytest.mark.parametrize("kind", KINDS)
def test_partial_remote_status_refused(module, tmp_path, kind):
    path, record = pointer(tmp_path, kind=kind)
    volume = volume_for(record, "starting")
    with pytest.raises(module.EvidenceError, match="terminal_remote_record_required"):
        module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert not markers(tmp_path / "archive")
