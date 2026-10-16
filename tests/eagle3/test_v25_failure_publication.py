"""Transport failure publication with real local evidence writes and no allocation."""

import importlib.util
import json
import os
import subprocess
import sys
import time
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import SimpleNamespace

import pytest

RUN_ID = "20261009-010101-abcdef012345"


@pytest.fixture
def transport(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "v25_failure_test", Path("scripts/modal_eagle3_native_prototype_v25.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delitem(sys.modules, "native_evidence_budget", raising=False)
    return module


class Volume:
    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1

    def reload(self):
        pass


def prepare_local_worker(module, tmp_path, monkeypatch, *, child_error=None):
    """Keep real ownership, claims, status and failure IO; replace GPU boundaries."""
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "manifest.json").write_text("{}")
    monkeypatch.setattr(module, "verify", lambda *a: {"files": {}})
    monkeypatch.setattr(module, "install_budget", lambda *a: None)
    monkeypatch.setattr(module, "allocation", lambda *a: {})
    monkeypatch.setattr(module, "check_allocation_bytes", lambda *a: None)
    monkeypatch.setattr(module, "model_mount", lambda *a: {})
    monkeypatch.setattr(module, "gpu_idle", lambda *a: {})

    def child(*a):
        if child_error is not None:
            raise child_error
        return {"fixture_only": True}

    monkeypatch.setattr(module, "run_child", child)
    volume = Volume()
    root = tmp_path / "evidence"
    return stage, root, volume


def run_worker(module, stage, root, volume):
    return module.run_worker(
        stage,
        "a" * 64,
        "b" * 64,
        RUN_ID,
        b"{}",
        "c" * 64,
        {},
        root,
        volume,
        started=time.monotonic(),
    )


def wrap_bootstrap(module, stage, root, volume, monkeypatch):
    source = b"fixture frozen transport"
    (stage / "transport.py").write_bytes(source)
    monkeypatch.setattr(module, "REMOTE_STAGE", stage)
    actual_path = module.Path
    monkeypatch.setattr(module, "Path", lambda p: root if p == "/evidence" else actual_path(p))
    sdk = SimpleNamespace(
        __version__="1.5.1", Volume=SimpleNamespace(from_name=lambda *a, **kw: volume)
    )
    monkeypatch.setitem(sys.modules, "modal", sdk)

    class Loader:
        def create_module(self, spec):
            return None

        def exec_module(self, target):
            target.run_worker = module.run_worker

    monkeypatch.setattr(
        module.importlib.util,
        "spec_from_file_location",
        lambda name, path: ModuleSpec(name, Loader()),
    )
    return module.sha(source)


def test_child_failure_publishes_failed_status_and_preserves_primary(
    transport, tmp_path, monkeypatch
):
    primary = RuntimeError("full native study child failed: exit 1")
    stage, root, volume = prepare_local_worker(
        transport, tmp_path, monkeypatch, child_error=primary
    )
    with pytest.raises(RuntimeError) as caught:
        run_worker(transport, stage, root, volume)
    assert caught.value is primary
    output = root / RUN_ID
    failure = transport.load((output / "failure-override.json").read_bytes())
    status = transport.load((output / "launcher-status.json").read_bytes())
    assert status == failure
    assert status["status"] == "failed"
    assert status["error"] == repr(primary)
    assert status["full_protocol_executed"] is False
    assert volume.commits == 3


def test_delegated_failure_is_not_republished_by_bootstrap(transport, tmp_path, monkeypatch):
    primary = RuntimeError("full native study child failed: exit 1")
    stage, root, volume = prepare_local_worker(
        transport, tmp_path, monkeypatch, child_error=primary
    )
    source_sha = wrap_bootstrap(transport, stage, root, volume, monkeypatch)
    with pytest.raises(RuntimeError) as caught:
        transport.worker("a" * 64, source_sha, RUN_ID, b"{}", "c" * 64, {})
    assert caught.value is primary
    assert getattr(primary, "__notes__", []) == []
    assert volume.commits == 3


def test_failure_snapshot_error_cannot_suppress_primary_record(transport, tmp_path, monkeypatch):
    primary = RuntimeError("model failed")

    def snapshot():
        raise OSError("snapshot unavailable")

    from contextlib import nullcontext

    monkeypatch.setitem(
        sys.modules,
        "native_evidence_budget",
        SimpleNamespace(_ROOT=tmp_path, emergency=nullcontext, snapshot=snapshot),
    )
    transport.failure(tmp_path, {"run_id": RUN_ID}, primary, Volume())
    record = transport.load((tmp_path / "failure-override.json").read_bytes())
    assert record["error"] == repr(primary)
    assert any("snapshot unavailable" in note for note in record["notes"])


@pytest.mark.parametrize("late_commit", [False, True])
def test_success_status_is_immutable_when_late_finalization_fails(
    transport, tmp_path, monkeypatch, late_commit
):
    stage, root, volume = prepare_local_worker(transport, tmp_path, monkeypatch)
    primary = OSError("late finalization failed")
    if late_commit:

        def commit():
            volume.commits += 1
            if volume.commits == 3:
                raise primary

        volume.commit = commit
    else:

        def readback(*a):
            raise primary

        monkeypatch.setattr(transport, "exact_files", readback)
    with pytest.raises(OSError) as caught:
        run_worker(transport, stage, root, volume)
    assert caught.value is primary
    output = root / RUN_ID
    status = transport.load((output / "launcher-status.json").read_bytes())
    failure = transport.load((output / "failure-override.json").read_bytes())
    assert status["status"] == "returned_pending_independent_audit"
    assert failure["status"] == "failed"
    assert failure["error"] == repr(primary)
    assert not any("FileExistsError" in note for note in getattr(primary, "__notes__", []))


@pytest.mark.parametrize("name", ["failure-override.json", "launcher-status.json"])
def test_torn_metadata_is_not_overwritten_and_other_record_is_attempted(
    transport, tmp_path, monkeypatch, name
):
    primary = RuntimeError("model failed")
    torn = tmp_path / name
    torn.write_bytes(b'{"torn":')
    volume = Volume()
    transport.failure(tmp_path, {"run_id": RUN_ID}, primary, volume)
    assert torn.read_bytes() == b'{"torn":'
    other = "launcher-status.json" if name == "failure-override.json" else "failure-override.json"
    record = transport.load((tmp_path / other).read_bytes())
    assert record["status"] == "failed"
    assert record["error"] == repr(primary)
    assert any("FileExistsError" in note for note in primary.__notes__)
    assert volume.commits == 1


def test_first_write_error_does_not_suppress_status_or_primary(transport, tmp_path, monkeypatch):
    primary = RuntimeError("model failed")
    original = transport.exclusive

    def write(path, raw, **kw):
        if path.name == "failure-override.json":
            raise OSError("override disk error")
        original(path, raw, **kw)

    monkeypatch.setattr(transport, "exclusive", write)
    volume = Volume()
    transport.failure(tmp_path, {"run_id": RUN_ID}, primary, volume)
    status = transport.load((tmp_path / "launcher-status.json").read_bytes())
    assert status["status"] == "failed"
    assert status["error"] == repr(primary)
    assert any("override disk error" in note for note in status["notes"])
    assert volume.commits == 1


@pytest.mark.parametrize("bootstrap", [False, True])
def test_occupied_run_is_untouched_in_bootstrap_and_delegated_paths(
    transport, tmp_path, monkeypatch, bootstrap
):
    stage, root, volume = prepare_local_worker(transport, tmp_path, monkeypatch)
    output = root / RUN_ID
    output.mkdir(parents=True)
    old = {"prior-result.json": b"immutable result", "failure-override.json": b'{"torn":'}
    for name, raw in old.items():
        (output / name).write_bytes(raw)
    source_sha = wrap_bootstrap(transport, stage, root, volume, monkeypatch)
    with pytest.raises(ValueError if bootstrap else FileExistsError):
        transport.worker(
            "a" * 64, "x" * 64 if bootstrap else source_sha, RUN_ID, b"{}", "c" * 64, {}
        )
    assert {p.name: p.read_bytes() for p in output.iterdir()} == old
    assert volume.commits == 0


@pytest.mark.parametrize("sdk_available", [False, True])
def test_bootstrap_preserves_local_failure_before_sdk_access(
    transport, tmp_path, monkeypatch, sdk_available
):
    stage, root, volume = prepare_local_worker(transport, tmp_path, monkeypatch)
    wrap_bootstrap(transport, stage, root, volume, monkeypatch)
    if not sdk_available:
        original = transport.importlib.import_module

        def unavailable(name):
            if name == "modal":
                raise ImportError("SDK unavailable")
            return original(name)

        monkeypatch.setattr(transport.importlib, "import_module", unavailable)
    with pytest.raises(ValueError, match="bootstrap differs") as caught:
        transport.worker("a" * 64, "x" * 64, RUN_ID, b"{}", "c" * 64, {})
    output = root / RUN_ID
    for name in ("launcher-status.json", "failure-override.json"):
        record = transport.load((output / name).read_bytes())
        assert record["status"] == "failed"
        assert record["error"] == repr(caught.value)
    assert volume.commits == int(sdk_available)
    if not sdk_available:
        assert any("SDK unavailable" in note for note in caught.value.__notes__)


def test_invalid_run_id_never_selects_output(transport, monkeypatch):
    monkeypatch.setattr(transport, "Path", lambda *a: pytest.fail("output selected"))
    with pytest.raises(ValueError, match="canonical"):
        transport.worker("a" * 64, "b" * 64, "../foreign-run", b"{}", "c" * 64, {})


def test_commit_failure_preserves_primary_and_published_bytes(transport, tmp_path):
    primary = RuntimeError("model failed")

    def commit():
        raise OSError("commit failed")

    transport.failure(tmp_path, {"run_id": RUN_ID}, primary, SimpleNamespace(commit=commit))
    assert any("commit failed" in note for note in primary.__notes__)
    failure = transport.load((tmp_path / "failure-override.json").read_bytes())
    assert failure["error"] == repr(primary)
    assert transport.load((tmp_path / "launcher-status.json").read_bytes())["status"] == "failed"


def test_actual_child_failure_keeps_raw_error_cleanup_and_failed_status(tmp_path):
    stage = tmp_path / "stage"
    scripts = stage / "bundle/source/scripts"
    scripts.mkdir(parents=True)
    (stage / "manifest.json").write_text("{}")
    (stage / "bundle/protocol.json").write_text("{}")
    for name in ("native_evidence_budget.py", "native_evidence_io.py"):
        (scripts / name).write_bytes((Path("scripts") / name).read_bytes())
    (scripts / "eagle3_native_study.py").write_text("""
import json
strict_json = json.loads
def run(config, path, expected, output, *, started):
    output.mkdir()
    (output / "raw.bin").write_bytes(bytes([1,255,2,254]))
    raise ValueError("fixture native context differs")
""")
    # Isolate real evidence-budget interception and preserve actual CHILD dispatch.
    program = r"""
import importlib.util,json,pathlib,sys,time
root=pathlib.Path(sys.argv[1]);stage=root/'stage'
spec=importlib.util.spec_from_file_location('v25_child_test',sys.argv[2])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
files=m.inventory(stage,time.monotonic()+10);files.pop('manifest.json')
m.verify=lambda *a: {'files':files}
m.model_mount=lambda *a: {'fixture_only':True}
m.gpu_idle=lambda *a: {'fixture_only':True}
m.descendants=lambda *a: {}
m.subreaper=lambda *a: 0
class Volume:
 def __init__(self):self.commits=0
 def commit(self):self.commits+=1
 def reload(self):pass
volume=Volume()
evidence={role:(role+' fixture').encode() for role in m.EVIDENCE_ROLES}
manifest='a'*64;source='b'*64
review=dict(profile=m.PROFILE,authenticated_workspace=m.PROFILE,
 manifest_sha256=manifest,source_sha256=source,checked_unix=time.time(),
 approved=True,no_duplicate_job=True,active_tasks=0,maximum_cost_usd=19.,
 reserved_total_before_usd=0.,allowance_usd=30.,model_cache_id=m.CACHE_ID,
 compute_storage_egress_within_cap=True,evidence={
 role:dict(path=role,bytes=len(raw),sha256=m.sha(raw)) for role,raw in evidence.items()})
raw=m.canonical(review);rid='20261009-010101-abcdef012345';output=root/'volume'/rid
try:
 m.run_worker(stage,manifest,source,rid,raw,m.sha(raw),evidence,
              root/'volume',volume,started=time.monotonic())
except RuntimeError as error:
 assert str(error)=='full native study child failed: exit 1',repr(error)
 assert not getattr(error,'__notes__',[])
else:raise AssertionError('failed study returned successfully')
assert (output/'runtime/raw.bin').read_bytes()==bytes([1,255,2,254])
assert 'ValueError: fixture native context differs' in (output/'child.stderr').read_text()
assert m.load((output/'process-cleanup.json').read_bytes())['returncode']==1
failure=m.load((output/'failure-override.json').read_bytes())
assert failure==m.load((output/'launcher-status.json').read_bytes())
assert failure['status']=='failed' and failure['evidence_budget']['reserved']>0
assert (root/'volume/permanent-claims'/ (m.CLAIM+'.json')).is_file()
assert volume.commits==3
print(json.dumps(dict(verified=True,fixture_only=True,commits=volume.commits)))
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            program,
            str(tmp_path),
            str(Path("scripts/modal_eagle3_native_prototype_v25.py").resolve()),
        ],
        env=dict(os.environ, PYTHONPATH=str(Path("src").resolve())),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["verified"] is True
