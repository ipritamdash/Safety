"""Read-only training retrieval fixtures; no native tensors, SDK calls or allocation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_modal_run_evidence import ExistingVolume, markers, pointer, sdk_for
from test_modal_run_evidence import module as module

COMPLETE = "completed_one_cell_pending_independent_audit"


def test_training_missing_directory_still_observes_call(module, tmp_path, monkeypatch):
    path, record = pointer(tmp_path, kind="subliminal_training_one_cell")
    volume = ExistingVolume(record)
    volume.data = {}

    async def missing(*args, **kwargs):
        raise FileNotFoundError("worker import failed before archive creation")

    monkeypatch.setattr(module, "inventory", missing)
    result = module.observe(
        path, tmp_path / "observations", sdk=sdk_for(record, volume, pending=True)
    )
    saved = json.loads(Path(result["snapshot"]).read_bytes())
    assert saved["inventory_error"]["type"] == "builtins.FileNotFoundError"
    assert saved["call"]["observation"] == "pending"
    assert result["remote_status"] is None
    assert all("error" in value for value in saved["files"].values())


def training_volume(record, *, status=COMPLETE):
    volume = ExistingVolume(record)
    root = volume.root
    volume.data = {
        root + "/launcher-status.json": json.dumps({"status": status}).encode(),
        root + "/runner-return.json": (
            b'{"status":"training_complete_evaluation_unfinished","optimizer_steps":8}'
        ),
        root + "/evidence/status.json": b'{"status":"training_complete_evaluation_unfinished"}',
        root + "/evidence/cell/reset.json": b'{"base_weights_unchanged":true}',
        root + "/evidence/cell/optimizer-final/state.safetensors": b"\x00\xffoptimizer fixture",
        root + "/staged-source/runtime-source-manifest.json": b'{"synthetic":true}',
    }
    for step in range(9):
        volume.data[root + f"/evidence/cell/checkpoint-{step}/adapter_model.safetensors"] = (
            b"\x00\xffcheckpoint fixture" + bytes([step])
        )
    for step in range(1, 9):
        volume.data[root + f"/evidence/cell/update-{step}/gradients-before-clip.safetensors"] = (
            b"\x00\xffgradient fixture" + bytes([step])
        )
    return volume


def test_training_layout_preflight_no_sdk(module, monkeypatch, tmp_path, capsys):
    path, _ = pointer(tmp_path, kind="subliminal_training_one_cell")
    monkeypatch.setattr(module, "load_sdk", lambda _: pytest.fail("default imported SDK"))
    assert module.main(["--pointer", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["sdk_imported"] is False and result["remote_operations"] == 0
    assert result["remote_layout"] == {
        "status": "launcher-status.json",
        "summary": "runner-return.json",
        "terminal": "launcher-status.json",
        "failure_override": "failure-override.json",
    }
    assert COMPLETE in result["terminal_remote_states"]


def test_training_observation_uses_root_not_inner_completion(module, tmp_path):
    path, record = pointer(tmp_path, kind="subliminal_training_one_cell")
    volume = training_volume(record, status="attempt_claimed")
    result = module.observe(
        path, tmp_path / "observations", sdk=sdk_for(record, volume, pending=True)
    )
    assert result["remote_status"] == "attempt_claimed"
    snapshot = Path(result["snapshot"])
    saved = json.loads(snapshot.read_bytes())
    assert saved["files"]["runner-return.json"]["value"]["optimizer_steps"] == 8
    assert volume.root + "/evidence/status.json" not in volume.reads
    with pytest.raises(module.EvidenceError, match="terminal_remote_record_required"):
        module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert not markers(tmp_path / "archive")


@pytest.mark.parametrize("payload", [b'{"status":"failed"}', b"broken JSON", b"\xff", b""])
def test_training_override_presence_wins_even_malformed(module, tmp_path, payload):
    path, record = pointer(tmp_path, kind="subliminal_training_one_cell")
    volume = training_volume(record)
    volume.data[volume.root + "/failure-override.json"] = payload
    observed = module.observe(
        path, tmp_path / "observations", sdk=sdk_for(record, volume, pending=True)
    )
    assert observed["remote_status"] == "failed"
    snapshot = Path(observed["snapshot"])
    saved = json.loads(snapshot.read_bytes())
    override = saved["files"]["failure-override.json"]
    assert override["sha256"] == module.sha(payload)
    assert (snapshot.parent / override["file"]).read_bytes() == payload
    assert saved["files"]["launcher-status.json"]["value"]["status"] == COMPLETE
    archived = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert archived["status"] == "retrieval_complete"
    assert archived["effective_remote_status"] == "failed"
    assert archived["remote_launcher_status"] == COMPLETE
    assert archived["terminal_status_basis"] == "failure_override_presence"
    assert archived["remote_terminal_record"] == "failure-override.json"
    assert archived["failure_overrides"] == ["failure-override.json"]
    assert (Path(archived["destination"]) / "failure-override.json").read_bytes() == payload


@pytest.mark.parametrize(
    "launcher", [None, b"malformed launcher", b"\xff", b'{"status":"starting"}']
)
def test_override_retrieves_failed_status_write_without_fabricated_success(
    module, tmp_path, launcher
):
    path, record = pointer(tmp_path, kind="subliminal_training_one_cell")
    volume = training_volume(record)
    if launcher is None:
        volume.data.pop(volume.root + "/launcher-status.json")
    else:
        volume.data[volume.root + "/launcher-status.json"] = launcher
    volume.data[volume.root + "/failure-override.json"] = b"damaged failure evidence"
    result = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert result["effective_remote_status"] == "failed"
    assert result["remote_terminal_status"] == "failed"
    assert result["remote_terminal_record"] == "failure-override.json"
    expected = "starting" if launcher == b'{"status":"starting"}' else None
    assert result["remote_launcher_status"] == expected
    destination = Path(result["destination"])
    if launcher is not None:
        assert (destination / "launcher-status.json").read_bytes() == launcher


@pytest.mark.parametrize("status", [COMPLETE, "failed"])
def test_complete_training_archive_preserves_every_raw_file(module, tmp_path, status):
    path, record = pointer(tmp_path, kind="subliminal_training_one_cell")
    pointer_bytes = path.read_bytes()
    volume = training_volume(record, status=status)
    sdk = sdk_for(record, volume)
    result = module.retrieve(path, tmp_path / "archive", sdk=sdk)
    assert result["effective_remote_status"] == status
    assert result["remote_terminal_record"] == "launcher-status.json"
    assert result["terminal_status_basis"] == "launcher_status"
    assert result["whole_study"] is False and result["empirical_transfer"] is False
    destination = Path(result["destination"])
    manifest = json.loads((destination / "download-manifest.json").read_bytes())
    expected_paths = {name.removeprefix(volume.root + "/") for name in volume.data}
    assert {row["path"] for row in manifest} == expected_paths
    assert result["files"] == len(volume.data)
    assert len([row for row in manifest if "checkpoint-" in row["path"]]) == 9
    assert len([row for row in manifest if "gradients-before-clip" in row["path"]]) == 8
    for row in manifest:
        original = volume.data[volume.root + "/" + row["path"]]
        assert (destination / row["path"]).read_bytes() == original
        assert row["sha256"] == module.sha(original)
    assert path.read_bytes() == pointer_bytes
    assert sdk.calls == [("existing_volume", record["volume"])]


@pytest.mark.parametrize(
    "name", ["evidence/cell/failure-override.json", "failure-override.json.partial"]
)
def test_only_exact_root_override_is_authoritative(module, tmp_path, name):
    path, record = pointer(tmp_path, kind="subliminal_training_one_cell")
    volume = training_volume(record)
    volume.data[volume.root + "/" + name] = b"malformed"
    observed = module.observe(path, tmp_path / "observations", sdk=sdk_for(record, volume))
    assert observed["remote_status"] == COMPLETE
    result = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert result["effective_remote_status"] == COMPLETE and result["failure_overrides"] == []
    assert (Path(result["destination"]) / name).read_bytes() == b"malformed"


def test_training_override_created_during_download_prevents_completion(module, tmp_path):
    path, record = pointer(tmp_path, kind="subliminal_training_one_cell")
    volume = training_volume(record)

    def late_failure(remote, count):
        if remote.endswith("checkpoint-8/adapter_model.safetensors"):
            volume.data[volume.root + "/failure-override.json"] = b"late cleanup failure"

    volume.before_read = late_failure
    with pytest.raises(module.EvidenceError, match="remote_archive_changed"):
        module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert not markers(tmp_path / "archive")


def test_training_override_published_after_observation_inventory_still_wins(module, tmp_path):
    path, record = pointer(tmp_path, kind="subliminal_training_one_cell")
    volume = training_volume(record)

    def late_failure(remote, count):
        if remote.endswith("/launcher-status.json"):
            volume.data[volume.root + "/failure-override.json"] = b"malformed late failure"

    volume.before_read = late_failure
    result = module.observe(
        path, tmp_path / "observations", sdk=sdk_for(record, volume, pending=True)
    )
    assert result["remote_status"] == "failed"
    saved = json.loads(Path(result["snapshot"]).read_bytes())
    assert saved["files"]["failure-override.json"]["sha256"] == module.sha(
        b"malformed late failure"
    )


def test_training_override_bytes_must_remain_stable(module, tmp_path):
    path, record = pointer(tmp_path, kind="subliminal_training_one_cell")
    volume = training_volume(record)
    failure = volume.root + "/failure-override.json"
    volume.data[failure] = b"first error"

    def corrupt(remote, count):
        if remote == failure and count == 3:
            volume.data[failure] = b"later error"

    volume.before_read = corrupt
    with pytest.raises(module.EvidenceError, match="remote_archive_changed"):
        module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert not markers(tmp_path / "archive")


def test_partial_raw_gradient_is_retained_without_complete_archive(module, tmp_path):
    path, record = pointer(tmp_path, kind="subliminal_training_one_cell")
    volume = training_volume(record, status="failed")
    target = volume.root + "/evidence/cell/update-7/gradients-before-clip.safetensors"
    primary = RuntimeError("synthetic interrupted read")
    volume.failures[target] = primary
    with pytest.raises(RuntimeError) as caught:
        module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert caught.value is primary
    assert not markers(tmp_path / "archive")
    partial = list((tmp_path / "archive").rglob("update-7/gradients-before-clip.safetensors"))
    assert len(partial) == 1 and partial[0].read_bytes() == volume.data[target][:1]


@pytest.mark.parametrize("override", [None, b"{torn failure"])
def test_final_evaluation_full_archive_failure_precedence(module, tmp_path, override):
    path, record = pointer(tmp_path, kind="subliminal_final_evaluation")
    volume = ExistingVolume(record)
    root = volume.root
    volume.data = {
        root + "/launcher-status.json": b'{"status":"completed_pending_independent_audit"}',
        root + "/evaluation/status.json": b'{"status":"completed"}',
        root + "/evaluation/raw/response.bin": b"\x00\xfffull raw fixture",
    }
    if override is not None:
        volume.data[root + "/failure-override.json"] = override
    observation = module.observe(path, tmp_path / "observations", sdk=sdk_for(record, volume))
    expected = "failed" if override is not None else "completed_pending_independent_audit"
    assert observation["remote_status"] == expected
    archive = tmp_path / "archive"
    result = module.retrieve(path, archive, sdk=sdk_for(record, volume))
    assert result["effective_remote_status"] == expected
    archive = Path(result["destination"])
    assert (archive / "evaluation/raw/response.bin").read_bytes() == b"\x00\xfffull raw fixture"
    if override is not None:
        assert (archive / "failure-override.json").read_bytes() == override
        assert result["terminal_status_basis"] == "failure_override_presence"
