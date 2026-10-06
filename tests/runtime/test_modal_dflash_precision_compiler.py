"""Allocation-free transport fixtures; not evidence of actual Modal execution."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts/modal_dflash_precision_compiler.py"


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("modal_dflash_precision_compiler", SOURCE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def staged(module, tmp_path):
    result = module.prepare(
        ROOT / "runs/attack-preparation/dflash-precision-compiler-proposal-v4", tmp_path / "stage"
    )
    return Path(result["stage"]), result["manifest_sha256"]


def review(module, tmp_path, manifest_sha):
    evidence = tmp_path / "authenticated-jobs-and-credits.json"
    evidence.write_bytes(b'"CPU test fixture, not actual account evidence"')
    row = {
        "profile": module.PROFILE,
        "manifest_sha256": manifest_sha,
        "checked_unix": time.time(),
        "approved_within_existing_allowance": True,
        "no_duplicate_job": True,
        "cpu_only": True,
        "maximum_cost_usd": 0.10,
        "reserved_total_before_usd": 28.34298277,
        "allowance_usd": 30,
        "evidence_files": {
            str(evidence): {
                "bytes": evidence.stat().st_size,
                "sha256": module.sha(evidence.read_bytes()),
            }
        },
    }
    path = tmp_path / "review.json"
    path.write_bytes(module.canonical(row))
    return path, module.sha(path.read_bytes())


class Volume:
    def __init__(self, failures=()):
        self.calls = 0
        self.failures = failures

    def commit(self):
        self.calls += 1
        if self.calls in self.failures:
            raise OSError("commit failure " + str(self.calls))


def fake_collector(module, monkeypatch, error=None):
    def collect(stage, output, work_seconds):
        assert (stage / "native/dflash_utils.py").is_file()
        assert 0 < work_seconds <= 120
        output.mkdir()
        result = {"status": "collected_pending_independent_audit", "scope": "CPU fixture"}
        (output / "inventory.json").write_bytes(module.canonical(result))
        if error is not None:
            raise error
        return result

    class Loader:
        def create_module(self, spec):
            return None

        def exec_module(self, imported):
            imported.collect = collect

    real = importlib.util.spec_from_file_location

    def load(name, path):
        if name == "dflash_compiler_frozen_collector":
            return importlib.util.spec_from_loader(name, Loader())
        return real(name, path)

    monkeypatch.setattr(module.importlib.util, "spec_from_file_location", load)


def test_default_frozen_preflight_imports_no_sdk_or_native_runtime(module, staged, tmp_path):
    stage, checksum = staged
    code = """
import runpy,sys
class Reject:
 def find_spec(self,name,*args):
  if name.split('.')[0] in {'modal','torch','triton','transformers'}:
   raise RuntimeError('forbidden preflight import '+name)
sys.meta_path.insert(0,Reject())
sys.argv=[sys.argv[1], '--stage',sys.argv[2], '--manifest-sha',sys.argv[3]]
runpy.run_path(sys.argv[0],run_name='__main__')
"""
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            str(stage / "source/modal_dflash_precision_compiler.py"),
            str(stage),
            checksum,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["allocated"] is False
    module.verify(stage, checksum, time.monotonic() + 30)
    assert not list(stage.rglob("*.pyc"))


def test_worker_claims_complete_source_and_final_readback(module, staged, tmp_path, monkeypatch):
    stage, checksum = staged
    path, review_sha = review(module, tmp_path, checksum)
    fake_collector(module, monkeypatch)
    old = sys.dont_write_bytecode
    monkeypatch.setattr(os, "link", lambda *args: pytest.fail("hard links are unsupported"))
    result = module.run_worker(
        stage,
        checksum,
        "20261007-010203-0123456789ab",
        path.read_bytes(),
        review_sha,
        tmp_path / "volume",
        Volume(),
    )
    assert sys.dont_write_bytecode is old
    assert result["status"] == "returned_pending_independent_audit"
    output = tmp_path / "volume" / result["run_id"]
    assert (output / "source/manifest.json").read_bytes() == (stage / "manifest.json").read_bytes()
    assert (tmp_path / "volume/permanent-claims" / (checksum + ".json")).exists()
    files = json.loads((output / "terminal-files.json").read_bytes())
    for row in files:
        data = (output / row["path"]).read_bytes()
        assert row == {"path": row["path"], "bytes": len(data), "sha256": module.sha(data)}
    assert not (output / "failure-override.json").exists()
    with pytest.raises(FileExistsError):
        module.run_worker(
            stage,
            checksum,
            "20261007-010204-0123456789ab",
            path.read_bytes(),
            review_sha,
            tmp_path / "volume",
            Volume(),
        )
    failed = tmp_path / "volume/20261007-010204-0123456789ab/failure-override.json"
    assert json.loads(failed.read_bytes())["status"] == "failed"


def test_final_commit_failure_overrides_prior_completion(module, staged, tmp_path, monkeypatch):
    stage, checksum = staged
    path, review_sha = review(module, tmp_path, checksum)
    fake_collector(module, monkeypatch)
    with pytest.raises(OSError, match="commit failure 4"):
        module.run_worker(
            stage,
            checksum,
            "20261007-010203-0123456789ab",
            path.read_bytes(),
            review_sha,
            tmp_path / "volume",
            Volume((4,)),
        )
    output = tmp_path / "volume/20261007-010203-0123456789ab"
    assert json.loads((output / "launcher-status.json").read_bytes())["status"].startswith(
        "returned"
    )
    assert json.loads((output / "failure-override.json").read_bytes())["status"] == "failed"


@pytest.mark.parametrize("override_commit_fails", [False, True])
def test_final_commit_deadline_overrun_is_authoritative_failure(
    module, staged, tmp_path, monkeypatch, override_commit_fails
):
    stage, checksum = staged
    path, review_sha = review(module, tmp_path, checksum)
    fake_collector(module, monkeypatch)
    clock = [100.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])

    class SlowFinalVolume(Volume):
        def commit(self):
            super().commit()
            if self.calls == 4:
                clock[0] = 221.0

    volume = SlowFinalVolume((5,) if override_commit_fails else ())
    with pytest.raises(TimeoutError, match="deadline exhausted") as caught:
        module.run_worker(
            stage,
            checksum,
            "20261007-010203-0123456789ab",
            path.read_bytes(),
            review_sha,
            tmp_path / "volume",
            volume,
            deadline=220.0,
        )
    output = tmp_path / "volume/20261007-010203-0123456789ab"
    assert volume.calls == 5
    assert json.loads((output / "launcher-status.json").read_bytes())["status"].startswith(
        "returned"
    )
    override = json.loads((output / "failure-override.json").read_bytes())
    assert override["status"] == "failed" and "TimeoutError" in override["error"]
    if override_commit_fails:
        assert any("commit failure 5" in note for note in caught.value.__notes__)


def test_collector_primary_survives_cleanup_commit_error(module, staged, tmp_path, monkeypatch):
    stage, checksum = staged
    path, review_sha = review(module, tmp_path, checksum)
    primary = RuntimeError("primary collector failure")
    fake_collector(module, monkeypatch, primary)
    with pytest.raises(RuntimeError) as caught:
        module.run_worker(
            stage,
            checksum,
            "20261007-010203-0123456789ab",
            path.read_bytes(),
            review_sha,
            tmp_path / "volume",
            Volume((2,)),
        )
    assert caught.value is primary
    assert "commit failure" in primary.__notes__[-1]
    assert not (tmp_path / "volume/20261007-010203-0123456789ab/launcher-status.json").exists()


@pytest.mark.parametrize("change", ["extra", "symlink", "source"])
def test_complete_source_closure_cannot_be_relaxed(module, staged, change):
    stage, checksum = staged
    if change == "extra":
        (stage / "extra.py").write_text("extra")
    elif change == "source":
        (stage / "source/dflash_precision_compiler_probe.py").write_text("changed")
    else:
        source = stage / "source/modal_dflash_precision_compiler.py"
        source.unlink()
        source.symlink_to(SOURCE)
    with pytest.raises(ValueError):
        module.verify(stage, checksum, time.monotonic() + 30)


class SDK:
    __version__ = "1.5.1"

    def __init__(self, duplicate=False, ambiguous=False):
        self.events = []
        self.duplicate, self.ambiguous = duplicate, ambiguous
        self.Image = SimpleNamespace(from_registry=self.image)
        self.Dict = SimpleNamespace(from_name=lambda *a, **k: self)
        self.Volume = SimpleNamespace(from_name=lambda *a, **k: "output-volume")
        self.App = lambda name: self
        self.app_id = "ap-test"

    def image(self, image):
        self.events.append(("image", image))
        return self

    def entrypoint(self, value):
        self.events.append(("entrypoint", value))
        return self

    def env(self, value):
        self.events.append(("environment", value))
        return self

    def add_local_dir(self, *args):
        self.events.append(("stage", args))
        return self

    def put(self, key, value, skip_if_exists):
        assert skip_if_exists is True
        self.events.append(("claim", key))
        return not self.duplicate

    def function(self, **kwargs):
        self.events.append(("function", kwargs))
        return lambda fn: self

    def run(self, detach):
        assert detach is True
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def spawn(self, *args):
        self.events.append(("spawn", args))
        if self.ambiguous:
            raise OSError("spawn outcome unknown")
        return SimpleNamespace(object_id="fc-test")


def test_exact_cpu_image_declaration_and_persistent_claim_chain(
    module, staged, tmp_path, monkeypatch
):
    stage, checksum = staged
    path, review_sha = review(module, tmp_path, checksum)
    monkeypatch.setenv("MODAL_PROFILE", module.PROFILE)
    monkeypatch.setitem(sys.modules, "modal_dflash_precision_compiler", module)
    sdk = SDK()
    result = module.submit(stage, checksum, path, review_sha, tmp_path / "operations", sdk=sdk)
    assert result["run_kind"] == "dflash_precision_compiler"
    assert result["monitoring_required"] is True
    assert sdk.events[0][0] == "claim"
    assert ("image", module.IMAGE) in sdk.events
    declaration = dict(sdk.events)["function"]
    assert "gpu" not in declaration
    assert declaration["cpu"] == (2, 2) and declaration["memory"] == (4096, 4096)
    assert declaration["timeout"] == 180 and declaration["startup_timeout"] == 60
    assert declaration["retries"] == 0 and declaration["max_containers"] == 1
    assert declaration["scaledown_window"] == 2
    assert declaration["volumes"] == {"/data": "output-volume"}
    with pytest.raises(FileExistsError):
        module.submit(stage, checksum, path, review_sha, tmp_path / "operations", sdk=sdk)
    assert len([event for event in sdk.events if event[0] == "spawn"]) == 1


@pytest.mark.parametrize("duplicate,ambiguous", [(True, False), (False, True)])
def test_remote_refusal_or_ambiguous_spawn_retains_claims(
    module, staged, tmp_path, monkeypatch, duplicate, ambiguous
):
    stage, checksum = staged
    path, review_sha = review(module, tmp_path, checksum)
    monkeypatch.setenv("MODAL_PROFILE", module.PROFILE)
    monkeypatch.setitem(sys.modules, "modal_dflash_precision_compiler", module)
    sdk = SDK(duplicate, ambiguous)
    with pytest.raises((ValueError, OSError)):
        module.submit(stage, checksum, path, review_sha, tmp_path / "operations", sdk=sdk)
    assert (tmp_path / "operations" / (checksum + ".claim.json")).exists()
    assert (tmp_path / "operations" / (checksum + ".submission-failure.json")).exists()
    if duplicate:
        assert not any(name == "spawn" for name, _ in sdk.events)


@pytest.mark.parametrize(
    "field,value",
    [
        ("checked_unix", float("nan")),
        ("checked_unix", time.time() - 700),
        ("maximum_cost_usd", 1),
        ("cpu_only", 1),
        ("allowance_usd", 31),
        ("reserved_total_before_usd", 30),
    ],
)
def test_allocation_review_fails_closed(module, staged, tmp_path, field, value):
    _, checksum = staged
    path, _ = review(module, tmp_path, checksum)
    data = json.loads(path.read_bytes())
    data[field] = value
    raw = json.dumps(data).encode()
    with pytest.raises(ValueError):
        module.allocation_review(raw, module.sha(raw), checksum)


def test_worker_early_sdk_import_failure_is_preserved(module, staged, tmp_path, monkeypatch):
    stage, checksum = staged
    path, review_sha = review(module, tmp_path, checksum)
    primary = ImportError("remote SDK missing")
    original = module.importlib.import_module

    def fail_sdk(name, *args):
        if name == "modal":
            raise primary
        return original(name, *args)

    monkeypatch.setattr(module.importlib, "import_module", fail_sdk)
    with pytest.raises(ImportError) as caught:
        module.run_worker(
            stage,
            checksum,
            "20261007-010203-0123456789ab",
            path.read_bytes(),
            review_sha,
            tmp_path / "volume",
            None,
        )
    assert caught.value is primary
    failure = tmp_path / "volume/20261007-010203-0123456789ab/failure-override.json"
    assert json.loads(failure.read_bytes())["error_type"] == "ImportError"


def test_duplicate_json_keys_are_not_silently_collapsed(module):
    with pytest.raises(ValueError, match="duplicate JSON"):
        module.load_json(b'{"schema":"first","schema":"second"}')


def test_local_claim_directory_fsync_failure_prevents_any_remote_activity(
    module, staged, tmp_path, monkeypatch
):
    stage, checksum = staged
    path, review_sha = review(module, tmp_path, checksum)
    monkeypatch.setenv("MODAL_PROFILE", module.PROFILE)
    monkeypatch.setattr(
        module,
        "sync_directory",
        lambda path: (_ for _ in ()).throw(OSError("local directory fsync failed")),
    )
    sdk = SDK()
    with pytest.raises(OSError, match="directory fsync"):
        module.submit(stage, checksum, path, review_sha, tmp_path / "operations", sdk=sdk)
    assert (tmp_path / "operations" / (checksum + ".claim.json")).exists()
    assert sdk.events == []


def test_sync_directory_primary_survives_close_failure(module, tmp_path, monkeypatch):
    primary = OSError("primary directory fsync")
    monkeypatch.setattr(module.os, "open", lambda *a: 999999)
    monkeypatch.setattr(module.os, "fsync", lambda *a: (_ for _ in ()).throw(primary))
    monkeypatch.setattr(
        module.os, "close", lambda *a: (_ for _ in ()).throw(OSError("secondary directory close"))
    )
    with pytest.raises(OSError) as caught:
        module.sync_directory(tmp_path)
    assert caught.value is primary
    assert "secondary directory close" in primary.__notes__[-1]
