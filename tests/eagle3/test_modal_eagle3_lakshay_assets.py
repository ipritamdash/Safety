"""CPU-only provisioning invariants; no network or Modal allocation."""

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "lakshay_assets_test", "scripts/modal_eagle3_lakshay_assets.py"
)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)
HISTORICAL = Path("runs/attack-preparation/eagle3-pranshu-assets-frozen-v1")


def test_full_historical_inventories_and_storage_reserve(tmp_path):
    stage = tmp_path / "stage"
    digest = m.prepare_stage(stage, HISTORICAL)
    spec = m.verify_stage(stage, digest)
    assert spec["models"] == m.MODELS
    for role in m.MODELS:
        assert (stage / f"{role}-blobs.json").read_bytes() == (
            HISTORICAL / f"{role}-blobs.json"
        ).read_bytes()
    assert spec["resources"]["model_bytes"] > 16_000_000_000
    assert float(spec["resources"]["residual_reserve_usd"]) > 0
    assert spec["resources"]["reserved_usd"] == "2.00"
    (stage / "launcher.py").write_text("changed")
    with pytest.raises(ValueError, match="source differs"):
        m.verify_stage(stage, digest)


def test_stage_no_replace_and_unlisted_member(tmp_path):
    digest = m.prepare_stage(tmp_path / "stage", HISTORICAL)
    with pytest.raises(FileExistsError):
        m.prepare_stage(tmp_path / "stage", HISTORICAL)
    (tmp_path / "stage" / "extra").write_bytes(b"x")
    with pytest.raises(ValueError, match="unexpected"):
        m.verify_stage(tmp_path / "stage", digest)


def test_inventory_hash_not_only_revision():
    data = (HISTORICAL / "target-blobs.json").read_bytes()
    with pytest.raises(ValueError, match="inventory bytes"):
        m.inventory(data + b" ", "target")


def test_local_claim_exclusive(tmp_path):
    path = tmp_path / "claim"
    m.exclusive(path, b"first")
    with pytest.raises(FileExistsError):
        m.exclusive(path, b"second")
    assert path.read_bytes() == b"first"


def test_lfs_and_git_hashes_and_extent(tmp_path):
    data = b"test payload"
    p = tmp_path / "model"
    p.write_bytes(data)
    entry = dict(
        rfilename="model", size=len(data), blobId=hashlib.sha1(b"blob 12\0" + data).hexdigest()
    )
    assert (
        m.hash_file(p, entry, time.monotonic() + 30)["sha256"] == hashlib.sha256(data).hexdigest()
    )
    entry["lfs"] = dict(sha256=hashlib.sha256(data).hexdigest())
    m.hash_file(p, entry, time.monotonic() + 30)
    p.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="payload differs"):
        m.hash_file(p, entry, time.monotonic() + 30)


@pytest.mark.parametrize("name", ["../x", "/x", "a/b", "a\\b", "", ".", ".."])
def test_bad_members(name):
    with pytest.raises(ValueError):
        m.leaf(name)


def review(digest="abc"):
    return dict(
        profile=m.PROFILE,
        workspace=m.PROFILE,
        active_tasks=0,
        stage_sha256=digest,
        reserve_usd="2.00",
        approved=True,
        remaining_allowance_usd="29",
        observed_at_unix=time.time(),
        predecessor_audit=dict(
            status="failed_before_download",
            run_id="old-run",
            archive_manifest_sha256="a" * 64,
            model_downloads_started=False,
            independently_verified=True,
        ),
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(active_tasks=1),
        dict(active_tasks=False),
        dict(workspace="other"),
        dict(remaining_allowance_usd="1"),
        dict(remaining_allowance_usd="NaN"),
        dict(approved=False),
        dict(observed_at_unix=0),
        dict(stage_sha256="wrong"),
    ],
)
def test_bad_admission(changes):
    value = review()
    value.update(changes)
    with pytest.raises(ValueError):
        m.admit(value, "abc")


def fake_stage(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    stage.mkdir()
    data = b"payload"
    inv = dict(
        id="fixture/model",
        sha="revision",
        siblings=[
            dict(
                rfilename="model.bin",
                size=len(data),
                lfs=dict(sha256=hashlib.sha256(data).hexdigest()),
            )
        ],
    )
    spec = dict(source_files={"launcher.py": "fixture"}, resources={"gpu": False})
    (stage / "stage.json").write_text("{}")
    (stage / "launcher.py").write_text("fixture")
    for role in m.MODELS:
        (stage / (role + "-blobs.json")).write_text(json.dumps(inv))
    monkeypatch.setattr(m, "verify_stage", lambda *a: spec)
    monkeypatch.setattr(m, "inventory", lambda *a: inv)

    def download(root, inv, entry, deadline):
        (root / entry["rfilename"]).write_bytes(data)
        return m.hash_file(root / entry["rfilename"], entry, deadline)

    monkeypatch.setattr(m, "download", download)
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace())
    return stage


class Volume:
    def __init__(self):
        self.commits = 0
        self.reloads = 0

    def commit(self):
        self.commits += 1

    def reload(self):
        self.reloads += 1


def test_commit_reload_full_readback_receipt(tmp_path, monkeypatch):
    stage = fake_stage(tmp_path, monkeypatch)
    volume = Volume()
    result = m.provision("run", "sha", stage, tmp_path / "models", volume)
    assert result["commit_reload_model_readback_verified"] is True
    assert (volume.commits, volume.reloads) == (2, 2)
    out = tmp_path / "models/eagle3-provisioning/run"
    receipt = json.loads((out / "receipt.json").read_text())
    assert set(receipt) == {"target", "draft"}
    assert receipt["target"]["files"]["model.bin"]["bytes"] == 7
    assert not (out / "failure-override.json").exists()
    with pytest.raises(FileExistsError):
        m.provision("run", "sha", stage, tmp_path / "models", volume)


def test_readback_corruption_failure_override(tmp_path, monkeypatch):
    stage = fake_stage(tmp_path, monkeypatch)

    class Corrupt(Volume):
        def reload(self):
            super().reload()
            (tmp_path / "models/eagle3-snapshots/target-revision/model.bin").write_bytes(b"bad")

    volume = Corrupt()
    with pytest.raises(ValueError, match="payload differs"):
        m.provision("run", "sha", stage, tmp_path / "models", volume)
    out = tmp_path / "models/eagle3-provisioning/run"
    assert json.loads((out / "failure-override.json").read_text())["status"] == "failed_no_retry"
    assert not (out / "status.json").exists()
    assert volume.commits == 2


def test_final_commit_failure_overrides_complete_status(tmp_path, monkeypatch):
    stage = fake_stage(tmp_path, monkeypatch)

    class Fail(Volume):
        def commit(self):
            super().commit()
            if self.commits == 2:
                raise RuntimeError("final commit failed")

    volume = Fail()
    with pytest.raises(RuntimeError, match="final commit"):
        m.provision("run", "sha", stage, tmp_path / "models", volume)
    out = tmp_path / "models/eagle3-provisioning/run"
    assert (out / "status.json").exists()
    assert (out / "failure-override.json").exists()
    assert volume.commits == 3


def test_successor_requires_audited_failed_predecessor():
    value = review()
    value.pop("predecessor_audit")
    with pytest.raises(ValueError, match="predecessor archive audit"):
        m.admit(value, "abc")
    value = review()
    value["predecessor_audit"]["model_downloads_started"] = True
    with pytest.raises(ValueError, match="predecessor archive audit"):
        m.admit(value, "abc")
    m.admit(review(), "abc")


def test_real_frozen_bootstrap_import_preserves_exact_stage(tmp_path, monkeypatch):
    # Execute the actual bootstrap source with its remote path mapped to a fixture.
    # Its importlib loader is real; only provision is a CPU no-network fixture.
    import inspect
    import textwrap

    stage = tmp_path / "frozen"
    stage.mkdir()
    source = b"def provision(run_id, stage_sha):\n    return {'run_id': run_id}\n"
    (stage / "launcher.py").write_bytes(source)
    manifest = m.canonical(dict(source_files={"launcher.py": m.sha(source)}))
    (stage / "stage.json").write_bytes(manifest)
    worker_source = textwrap.dedent(inspect.getsource(m.worker))
    worker_source = worker_source.replace(
        'Path("/opt/eagle-assets")', "Path(" + repr(str(stage)) + ")"
    )
    namespace = {}
    exec("from __future__ import annotations\n" + worker_source, namespace)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    assert namespace["worker"]("run", m.sha(manifest)) == {"run_id": "run"}
    assert sys.dont_write_bytecode is True
    assert {p.name for p in stage.iterdir()} == {"launcher.py", "stage.json"}


def test_v2_is_distinct_claim_and_image_disables_bytecode():
    import inspect

    assert m.CLAIM == "full-pinned-qwen3-assets-v2"
    assert '"PYTHONDONTWRITEBYTECODE": "1"' in inspect.getsource(m.submit)
