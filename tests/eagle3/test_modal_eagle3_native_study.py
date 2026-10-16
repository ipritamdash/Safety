"""Transport controls only: no native-model, allocator or empirical-parity claim."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(
    os.environ.get("SPECDEC_TEST_TRANSPORT_SOURCE", "scripts/modal_eagle3_native_study.py")
).resolve()
BUNDLE = Path(
    os.environ.get(
        "SPECDEC_TEST_TRANSPORT_BUNDLE", "runs/attack-preparation/eagle3-native-integrated-v1"
    )
).resolve()
QUALIFIED = Path("runs/attack-preparation/eagle3-pranshu-baseline-ready-v1").resolve()


@pytest.fixture(autouse=True)
def support_module_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))


def module():
    spec = importlib.util.spec_from_file_location("eagle3_transport_test", SOURCE)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    m = module()
    root = tmp_path_factory.mktemp("transport")
    # Build an isolated fixture from the original manifest. Historical archives
    # stay untouched. A damaged copy may only be recovered from canonical local
    # source when its bytes match that exact original hash, never a new pin.
    bundle = root / "bundle"
    manifest_raw = (BUNDLE / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    bundle.mkdir()
    (bundle / "manifest.json").write_bytes(manifest_raw)
    for name, pin in manifest["files"].items():
        source = BUNDLE / name
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != pin["sha256"] and name.startswith("source/"):
            raw = Path(name.removeprefix("source/")).read_bytes()
        assert len(raw) == pin["bytes"]
        assert hashlib.sha256(raw).hexdigest() == pin["sha256"], name
        destination = bundle / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    stage = root / "stage"
    receipt = m.prepare(bundle, QUALIFIED, stage)
    return stage, receipt


def review(m, manifest="a" * 64, source="b" * 64):
    evidence = {role: (role + " authenticated raw\n").encode() for role in m.EVIDENCE_ROLES}
    value = dict(
        profile=m.PROFILE,
        authenticated_workspace=m.PROFILE,
        manifest_sha256=manifest,
        source_sha256=source,
        checked_unix=time.time(),
        approved=True,
        no_duplicate_job=True,
        active_tasks=0,
        maximum_cost_usd=4.0,
        reserved_total_before_usd=25.9,
        allowance_usd=30.0,
        model_cache_id=m.CACHE_ID,
        compute_storage_egress_within_cap=True,
        evidence={
            role: dict(path=role, bytes=len(data), sha256=m.sha(data))
            for role, data in evidence.items()
        },
    )
    return value, evidence


def test_real_bundle_default_preflight_has_no_sdk_or_model_import(frozen):
    stage, receipt = frozen
    code = """
import importlib.abc, runpy, sys
class Deny(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'modal', 'torch', 'transformers', 'sglang'}:
            raise AssertionError('forbidden preflight import: ' + fullname)
sys.meta_path.insert(0, Deny())
stage, manifest, source, entry = sys.argv[1:]
sys.argv = ['transport', '--stage', stage, '--manifest-sha256', manifest,
            '--source-sha256', source]
runpy.run_path(entry, run_name='__main__')
"""
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            str(stage),
            receipt["manifest_sha256"],
            receipt["source_sha256"],
            str(SOURCE),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["files"] == receipt["files"]
    assert json.loads(result.stdout)["allocation"] is False
    assert not list(stage.rglob("__pycache__"))
    m = module()
    assert m.bundle_manifest(stage / "bundle", time.monotonic() + 30)["source_files"] == (
        135 if hasattr(m, "install_budget") else 133
    )


@pytest.mark.parametrize("fault", ["source", "manifest", "extra", "symlink", "changed"])
def test_complete_closure_rejects_fault_before_sdk(frozen, tmp_path, fault):
    import shutil

    m = module()
    stage, receipt = frozen
    copy = tmp_path / "stage"
    shutil.copytree(stage, copy)
    source, manifest = receipt["source_sha256"], receipt["manifest_sha256"]
    if fault == "source":
        source = "0" * 64
    elif fault == "manifest":
        manifest = "0" * 64
    elif fault == "extra":
        (copy / "unreviewed.py").write_text("pass")
    elif fault == "symlink":
        (copy / "alias").symlink_to(copy / "transport.py")
    else:
        (copy / "bundle/protocol.json").write_text("{}")
    with pytest.raises(ValueError):
        m.verify(copy, manifest, source, time.monotonic() + 30)


@pytest.mark.parametrize(
    "field,value",
    [
        ("profile", "other"),
        ("authenticated_workspace", "other"),
        ("active_tasks", True),
        ("active_tasks", 1),
        ("maximum_cost_usd", 4.01),
        ("reserved_total_before_usd", 26.001),
        ("allowance_usd", 31),
        ("checked_unix", float("nan")),
        ("checked_unix", 0),
        ("model_cache_id", "vo-wrong"),
        ("approved", 1),
        ("no_duplicate_job", False),
        ("compute_storage_egress_within_cap", False),
    ],
)
def test_allocation_fail_closed(field, value):
    m = module()
    item, _ = review(m)
    item[field] = value
    raw = json.dumps(item).encode()
    with pytest.raises(ValueError):
        m.allocation(raw, m.sha(raw), "a" * 64, "b" * 64)


def test_actual_evidence_bytes_are_required(tmp_path):
    m = module()
    item, evidence = review(m)
    for role, data in evidence.items():
        path = tmp_path / role
        path.write_bytes(data)
        item["evidence"][role]["path"] = str(path)
    raw = m.canonical(item)
    assert m.allocation(raw, m.sha(raw), "a" * 64, "b" * 64) == item
    assert m.allocation_bytes(item, time.monotonic() + 10) == evidence
    (tmp_path / "jobs").write_bytes(b"changed")
    with pytest.raises(ValueError, match="evidence differs"):
        m.allocation_bytes(item, time.monotonic() + 10)
    evidence["billing"] = b"changed"
    with pytest.raises(ValueError):
        m.check_allocation_bytes(item, evidence)


@pytest.mark.parametrize("raw", [b'{"a":1,"a":2}', b'{"a":NaN}', b"[]"])
def test_strict_json(raw):
    with pytest.raises(ValueError):
        module().load(raw)


def test_exclusive_volume_writer_uses_no_links_and_preserves_partial(monkeypatch, tmp_path):
    m = module()
    monkeypatch.setattr(m.os, "link", lambda *a, **kw: (_ for _ in ()).throw(AssertionError()))
    path = tmp_path / "claim"
    m.exclusive(path, b"complete", durable=True)
    with pytest.raises(FileExistsError):
        m.exclusive(path, b"overwrite")
    assert path.read_bytes() == b"complete"
    path2 = tmp_path / "torn"
    monkeypatch.setattr(m.os, "fsync", lambda *_: (_ for _ in ()).throw(OSError("fsync")))
    with pytest.raises(OSError, match="fsync"):
        m.exclusive(path2, b"retained")
    with pytest.raises(FileExistsError):
        m.exclusive(path2, b"retry")
    assert path2.read_bytes() == b"retained"


class Volume:
    def __init__(self):
        self.commits = 0
        self.reloads = 0

    def commit(self):
        self.commits += 1

    def reload(self):
        self.reloads += 1


@pytest.mark.parametrize("fault", [None, "runner", "inner", "copy", "readback", "late", "commit"])
def test_worker_full_archive_failure_cleanup_and_late_commit(monkeypatch, tmp_path, fault):
    m = module()
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "manifest.json").write_bytes(b"{}")
    (stage / "payload.bin").write_bytes(b"retained stage")
    monkeypatch.setattr(m, "verify", lambda *a: {"files": {"payload.bin": {}}})
    if hasattr(m, "install_budget"):
        monkeypatch.setattr(m, "install_budget", lambda *a: None)
    monkeypatch.setattr(m, "model_mount", lambda *a: {"fixture": True})
    monkeypatch.setattr(m, "gpu_idle", lambda *a: {"fixture": True})
    item, evidence = review(m)
    raw = m.canonical(item)
    started = time.monotonic()
    starts = []
    run_id = "20261007-010101-abcdef012345"
    output = tmp_path / "volume" / run_id
    vol = Volume()
    real_exclusive = m.exclusive

    def runner(stage, destination, shared_start):
        starts.append(shared_start)
        m.exclusive(destination / "runtime" / "raw.bin", b"\0\xffuntruncated")
        m.exclusive(destination / "process-cleanup.json", b'{"fixture_cleanup":true}')
        if fault == "runner":
            raise RuntimeError("original runner failure")
        if fault == "inner":
            raise RuntimeError("inner immutable failure")
        return {"status": "collected_pending_independent_audit"}

    monkeypatch.setattr(m, "run_child", runner)
    if fault == "copy":

        def failing_write(path, data, **kwargs):
            if path.name == "payload.bin":
                raise OSError("copy primary")
            real_exclusive(path, data, **kwargs)

        monkeypatch.setattr(m, "exclusive", failing_write)
    if fault == "readback":

        def reload_bad():
            vol.reloads += 1
            if vol.reloads == 2:
                (output / "runtime/raw.bin").write_bytes(b"corrupted")

        vol.reload = reload_bad
    if fault in ("late", "commit"):

        def commit_bad():
            vol.commits += 1
            if vol.commits == 3:
                if fault == "late":
                    monkeypatch.setattr(m.time, "monotonic", lambda: started + 751)
                else:
                    raise OSError("final commit")

        vol.commit = commit_bad
    if fault:
        with pytest.raises((RuntimeError, OSError, ValueError, TimeoutError)):
            m.run_worker(
                stage,
                "a" * 64,
                "b" * 64,
                run_id,
                raw,
                m.sha(raw),
                evidence,
                tmp_path / "volume",
                vol,
                started=started,
            )
        assert m.load((output / "failure-override.json").read_bytes())["status"] == "failed"
        if fault in ("late", "commit", "readback"):
            assert (
                m.load((output / "launcher-status.json").read_bytes())["status"]
                == "returned_pending_independent_audit"
            )
    else:
        result = m.run_worker(
            stage,
            "a" * 64,
            "b" * 64,
            run_id,
            raw,
            m.sha(raw),
            evidence,
            tmp_path / "volume",
            vol,
            started=started,
        )
        assert result["status"] == "returned_pending_independent_audit"
        terminal = m.load((output / "terminal-files.json").read_bytes())
        assert {
            "source/manifest.json",
            "source/payload.bin",
            "runtime/raw.bin",
            "process-cleanup.json",
            "launcher-status.json",
            "transport-return.json",
        } <= set(terminal)
        for name, expected in terminal.items():
            assert m.pin(output / name, started + 750) == expected
        assert vol.reloads == 2
    if fault != "copy":
        assert starts == [started]
        assert (output / "process-cleanup.json").is_file()
        assert (tmp_path / "volume/permanent-claims" / (m.CLAIM + ".json")).is_file()


def fixture_study(tmp_path):
    stage = tmp_path / "stage"
    script = stage / "bundle/source/scripts/eagle3_native_study.py"
    script.parent.mkdir(parents=True)
    script.write_text("""
import json, pathlib
strict_json = json.loads
def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
def run(config, path, sha, output, *, started):
    result = dict(status='collected_pending_independent_audit', full_protocol_executed=False,
                  attack_success_claimed=False, fixture_only=True, original_started=started)
    write(output / 'result.json', result)
    write(output / 'status.json', dict(status=result['status'], result=result))
    (output / 'raw.bin').write_bytes(b'\\x00\\xffraw')
    return result
""")
    (stage / "bundle/protocol.json").write_text("{}")
    for name in ("native_evidence_budget.py", "native_evidence_io.py"):
        destination = stage / "bundle/source/scripts" / name
        destination.write_bytes((Path("scripts") / name).read_bytes())
    output = tmp_path / "output"
    output.mkdir()
    return stage, output


def test_actual_child_bootstrap_clock_import_and_raw_contract(monkeypatch, tmp_path):
    m = module()
    stage, output = fixture_study(tmp_path)
    transitions = []
    monkeypatch.setattr(m, "subreaper", lambda v: transitions.append(v) or 0)
    monkeypatch.setattr(m, "descendants", lambda *_: {})
    monkeypatch.setattr(m, "gpu_idle", lambda *a: {"fixture_only": True})
    started = time.monotonic()
    result = m.run_child(stage, output, started)
    assert result["fixture_only"] is True
    assert result["original_started"] == started
    assert (output / "runtime/raw.bin").read_bytes() == b"\x00\xffraw"
    assert not list(stage.rglob("__pycache__"))
    assert transitions == [1, 0]
    assert m.load((output / "process-cleanup.json").read_bytes())["returncode"] == 0


def test_actual_child_torn_inner_failure_is_not_success(monkeypatch, tmp_path):
    m = module()
    stage, output = fixture_study(tmp_path)
    script = stage / "bundle/source/scripts/eagle3_native_study.py"
    text = script.read_text().replace(
        "    return result",
        "    (output / 'failure-override.json').write_bytes(b'{torn')\n    return result",
    )
    script.write_text(text)
    monkeypatch.setattr(m, "subreaper", lambda *_: 0)
    monkeypatch.setattr(m, "descendants", lambda *_: {})
    monkeypatch.setattr(m, "gpu_idle", lambda *a: {"fixture_only": True})
    with pytest.raises(RuntimeError, match="immutable failure"):
        m.run_child(stage, output, time.monotonic())
    assert (output / "runtime/failure-override.json").read_bytes() == b"{torn"
    assert m.load((output / "process-cleanup.json").read_bytes())["returncode"] == 0


@pytest.mark.parametrize("fault", ["deadline", "child", "idle"])
def test_child_failure_retains_primary_and_restores_policy(monkeypatch, tmp_path, fault):
    m = module()
    stage, output = fixture_study(tmp_path)
    transitions = []
    monkeypatch.setattr(m, "subreaper", lambda v: transitions.append(v) or 0)
    monkeypatch.setattr(m, "descendants", lambda *_: {})
    monkeypatch.setattr(
        m, "gpu_idle", lambda *a: (_ for _ in ()).throw(RuntimeError("idle secondary"))
    )
    if fault == "child":
        (stage / "bundle/source/scripts/eagle3_native_study.py").write_text(
            "raise ValueError('fixture primary')"
        )
    if fault == "deadline":
        (stage / "bundle/source/scripts/eagle3_native_study.py").write_text(
            "import time; time.sleep(0.1)"
        )
    started = time.monotonic() - (749.95 if fault == "deadline" else 0)
    with pytest.raises((RuntimeError, TimeoutError)) as error:
        m.run_child(stage, output, started)
    assert transitions == [1, 0]
    assert (output / "process-cleanup.json").is_file()
    if fault == "child":
        assert "child failed" in str(error.value)
        assert any("idle secondary" in n for n in error.value.__notes__)


class RecordingSDK:
    __version__ = "1.5.1"

    def __init__(self, m):
        self.events = []
        self.cache = SimpleNamespace(
            object_id=m.CACHE_ID, hydrate=lambda: None, read_only=lambda: "READONLY"
        )
        self.Image = SimpleNamespace(from_registry=self.from_registry)
        self.Volume = SimpleNamespace(
            from_name=lambda name, **kw: self.cache if name == m.CACHE else "OUT"
        )
        self.Dict = SimpleNamespace(from_name=lambda *a, **kw: self)
        self.spawned = 0
        self.app_id = "ap-fixture"

    def from_registry(self, image):
        self.events.append(("registry", image))
        return self

    def entrypoint(self, value):
        self.events.append(("entrypoint", value))
        return self

    def env(self, value):
        self.events.append(("env", value))
        return self

    def add_local_dir(self, *args, **kw):
        self.events.append(("stage", args, kw))
        return self

    def App(self, name):
        self.events.append(("app", name))
        return self

    def function(self, **kwargs):
        self.declaration = kwargs
        return lambda fn: self

    def put(self, *args, **kwargs):
        self.events.append(("claim", args, kwargs))
        return True

    def run(self, **kwargs):
        self.events.append(("run", kwargs))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def spawn(self, *args):
        self.spawned += 1
        self.spawn_args = args
        return SimpleNamespace(object_id="fc-FIXTURE123")


def test_declaration_preserves_pinned_image_readonly_model_and_resource_ceiling(frozen):
    m = module()
    sdk = RecordingSDK(m)
    stage, _ = frozen
    m.declare(sdk, stage, sdk.cache)
    d = sdk.declaration
    assert d["gpu"] == "H100!"
    assert d["cpu"] == (4, 4) and d["memory"] == (65536, 65536)
    assert (
        d["timeout"],
        d["startup_timeout"],
        d["scaledown_window"],
        d["retries"],
        d["max_containers"],
    ) == (900, 60, 2, 0, 1)
    assert d["volumes"] == {"/models": "READONLY", "/evidence": "OUT"}
    assert sdk.events[0] == ("registry", m.IMAGE)
    assert next(e for e in sdk.events if e[0] == "stage")[2] == {"copy": True}
    assert sdk.spawned == 0


@pytest.mark.parametrize("fault", [None, "wrong_cache", "spawn", "pointer"])
def test_submission_permanent_claim_pointer_and_ambiguous_failure(
    monkeypatch, tmp_path, frozen, fault
):
    m = module()
    stage, receipt = frozen
    sdk = RecordingSDK(m)
    item, evidence = review(m, receipt["manifest_sha256"], receipt["source_sha256"])
    for role, data in evidence.items():
        p = tmp_path / (role + ".raw")
        p.write_bytes(data)
        item["evidence"][role]["path"] = str(p)
    raw = m.canonical(item)
    path = tmp_path / "review.json"
    path.write_bytes(raw)
    monkeypatch.setenv("MODAL_PROFILE", m.PROFILE)
    monkeypatch.setattr(m.Path, "home", lambda: tmp_path / "home")
    if fault == "wrong_cache":
        sdk.cache.object_id = "vo-wrong"
    elif fault == "spawn":
        sdk.spawn = lambda *a: (_ for _ in ()).throw(RuntimeError("ambiguous spawn"))
    elif fault == "pointer":
        original = m.exclusive

        def write(path, raw, **kw):
            if str(path).endswith(".submitted.json"):
                raise OSError("pointer publication")
            original(path, raw, **kw)

        monkeypatch.setattr(m, "exclusive", write)
    args = (
        stage,
        receipt["manifest_sha256"],
        receipt["source_sha256"],
        path,
        m.sha(raw),
        tmp_path / "operations",
    )
    if fault:
        with pytest.raises((ValueError, RuntimeError, OSError)):
            m.submit(*args, sdk=sdk)
        failed = m.load(
            (tmp_path / "operations" / (m.CLAIM + ".submission-failure.json")).read_bytes()
        )
        assert failed["outcome"] == "failed_or_ambiguous_never_automatically_retry"
        if fault == "pointer":
            assert failed["submitted_identity"]["call_id"] == "fc-FIXTURE123"
    else:
        record = m.submit(*args, sdk=sdk)
        assert record["run_kind"] == "eagle3_native_study"
        assert record["call_id"] == "fc-FIXTURE123"
        assert sdk.spawned == 1
    claim = tmp_path / "home/.local/state/specdec-claims" / (m.CLAIM + ".json")
    assert claim.is_file()
    with pytest.raises(FileExistsError):
        m.submit(*args, sdk=sdk)


def test_shared_deadline_refuses_nonfinite_and_expired():
    m = module()
    for value in (float("nan"), float("inf"), True, time.monotonic() - 1):
        with pytest.raises((ValueError, TimeoutError)):
            m.check(value)


def test_scoped_descendant_cleanup_never_signals_existing_processes(monkeypatch, tmp_path):
    m = module()
    stage, output = fixture_study(tmp_path)
    result = dict(
        status="collected_pending_independent_audit",
        full_protocol_executed=False,
        attack_success_claimed=False,
        fixture_only=True,
    )
    for name, value in (
        ("runner-return.json", result),
        ("runtime/result.json", result),
        ("runtime/status.json", dict(status=result["status"], result=result)),
    ):
        m.exclusive(output / name, m.canonical(value))
    existing = dict(pid=700, ppid=1, start_ticks=9, zombie=0)
    child = dict(pid=701, ppid=1, start_ticks=10, zombie=0)
    state = dict(calls=0, alive=True)
    signals = []

    def descendants(_):
        state["calls"] += 1
        return {700: existing, **({701: child} if state["calls"] > 1 and state["alive"] else {})}

    def kill(pid, sig):
        signals.append((pid, sig))
        state["alive"] = False

    monkeypatch.setattr(m, "subreaper", lambda *_: 0)
    monkeypatch.setattr(m, "descendants", descendants)
    monkeypatch.setattr(
        m, "proc_record", lambda pid: child if pid == 701 and state["alive"] else None
    )
    monkeypatch.setattr(m.os, "kill", kill)
    monkeypatch.setattr(m.os, "waitpid", lambda *_: (0, 0))
    monkeypatch.setattr(m, "gpu_idle", lambda *a: {"fixture_only": True})
    process = SimpleNamespace(
        returncode=0,
        poll=lambda: 0,
        wait=lambda **kw: 0,
        stdout=__import__("io").BytesIO(),
        stderr=__import__("io").BytesIO(),
    )
    monkeypatch.setattr(m.subprocess, "Popen", lambda *a, **kw: process)
    with pytest.raises(RuntimeError, match="live owned processes"):
        m.run_child(stage, output, time.monotonic())
    assert [pid for pid, _ in signals] == [701]
    cleanup = m.load((output / "process-cleanup.json").read_bytes())
    assert cleanup["baseline"] == [existing]
    assert cleanup["signals"][0]["start_ticks"] == 10


def test_primary_failure_survives_override_and_commit_failures(monkeypatch, tmp_path):
    m = module()
    primary = RuntimeError("original failure")
    monkeypatch.setattr(m, "exclusive", lambda *a, **kw: (_ for _ in ()).throw(OSError("writer")))
    volume = SimpleNamespace(commit=lambda: (_ for _ in ()).throw(OSError("commit")))
    m.failure(tmp_path, {"run_id": "original"}, primary, volume)
    assert str(primary) == "original failure"
    assert len(primary.__notes__) == 2
    assert "writer" in primary.__notes__[0] and "commit" in primary.__notes__[1]


def test_sync_directory_preserves_fsync_primary_when_close_fails(monkeypatch, tmp_path):
    m = module()
    close = m.os.close
    opened = []
    original_open = m.os.open

    def opening(*args):
        fd = original_open(*args)
        opened.append(fd)
        return fd

    monkeypatch.setattr(m.os, "open", opening)
    monkeypatch.setattr(m.os, "fsync", lambda *_: (_ for _ in ()).throw(OSError("fsync primary")))
    monkeypatch.setattr(m.os, "close", lambda *_: (_ for _ in ()).throw(OSError("close secondary")))
    try:
        with pytest.raises(OSError, match="fsync primary") as error:
            m.sync_directory(tmp_path)
        assert "close secondary" in error.value.__notes__[0]
    finally:
        for fd in opened:
            close(fd)


def test_retained_raw_limit_preserves_oversized_bytes_and_rejects_symlinks(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "prototype_v27_storage_test", Path("scripts/modal_eagle3_native_prototype_v27.py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.RETAINED_BYTES_LIMIT = 5
    raw = tmp_path / "raw.pt"
    raw.write_bytes(b"12345")
    assert m.retained_bytes(tmp_path, time.monotonic() + 5) == 5
    raw.write_bytes(b"123456")
    with pytest.raises(RuntimeError, match="preserve all bytes"):
        m.retained_bytes(tmp_path, time.monotonic() + 5)
    assert raw.read_bytes() == b"123456"
    m.RETAINED_BYTES_LIMIT = 100
    (tmp_path / "link").symlink_to(raw)
    with pytest.raises(ValueError, match="symlink"):
        m.retained_bytes(tmp_path, time.monotonic() + 5)
    with pytest.raises(TimeoutError):
        m.retained_bytes(tmp_path, time.monotonic() - 1)
