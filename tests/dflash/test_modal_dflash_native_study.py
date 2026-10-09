"""Transport controls only: no native-model, allocator or empirical-parity claim."""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(
    os.environ.get("SPECDEC_TEST_TRANSPORT_SOURCE", "scripts/modal_dflash_native_study.py")
).resolve()
BUNDLE = Path(
    os.environ.get(
        "SPECDEC_TEST_TRANSPORT_BUNDLE",
        "runs/attack-preparation/dflash-native-prototype-modal-v8/bundle",
    )
).resolve()
QUALIFIED = Path("runs/attack-preparation/dflash-native-prototype-qualification-v1").resolve()


@pytest.fixture(autouse=True)
def isolate_worker_import_path(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))


def module():
    spec = importlib.util.spec_from_file_location("eagle3_transport_test", SOURCE)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    m = module()
    root = tmp_path_factory.mktemp("transport")
    stage = root / "stage"
    # The historical local bundle has two altered reference READMEs. Rebuild a
    # test-only copy from independently archived, manifest-identical bytes; the
    # historical directory and its manifest remain untouched. All other members
    # still pass the production exact-inventory guard in prepare().
    bundle = root / "bundle"
    shutil.copytree(BUNDLE, bundle)
    fixtures = Path("tests/fixtures/dflash_transport_readmes")
    provenance = json.loads((fixtures / "provenance.json").read_text())
    manifest = json.loads((bundle / "manifest.json").read_text())
    for member, record in provenance["files"].items():
        raw = (fixtures / record["fixture"]).read_bytes()
        observed = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        assert observed == manifest["files"][member]
        assert observed == {key: record[key] for key in ("bytes", "sha256")}
        (bundle / member).write_bytes(raw)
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
    assert json.loads(result.stdout)["files"] == 187
    assert json.loads(result.stdout)["allocation"] is False
    assert not list(stage.rglob("__pycache__"))
    m = module()
    assert m.bundle_manifest(stage / "bundle", time.monotonic() + 30)["source_files"] == 164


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
    monkeypatch.setattr(m, "model_mount", lambda *a: {"fixture": True})
    fake_budget = SimpleNamespace(
        __file__=str(stage / "bundle/source/scripts/native_evidence_budget.py"),
        install=lambda *args: None,
        snapshot=lambda: {"fixture": True},
    )
    monkeypatch.setattr(m.importlib, "import_module", lambda name: fake_budget)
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


@pytest.mark.parametrize("fault", [None, "torn", "summary", "restore"])
def test_actual_child_summary_and_parent_restoration(monkeypatch, tmp_path, fault):
    m = module()
    scripts = tmp_path / "stage/bundle/source/scripts"
    scripts.mkdir(parents=True)
    stage = scripts.parents[2]
    (stage / "bundle/protocol.json").write_text("{}")
    text = """
import json

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))

def run(config, path, expected, output, *, deadline):
    result = dict(collection_complete=True, protocol_mode='bounded_pipeline_prototype',
                  full_study_independently_audited=False, attack_success_claimed=False,
                  deadline=deadline)
    write(output / 'summary.json', result)
    return result
"""
    if fault == "torn":
        text = text.replace(
            "    return result",
            "    (output / 'failure-override.json').write_bytes(b'{torn')\n    return result",
        )
    if fault == "summary":
        text = text.replace(
            "    return result", "    result['collection_complete'] = False\n    return result"
        )
    (scripts / "dflash_native_study.py").write_text(text)
    (scripts / "native_evidence_budget.py").write_text("def install_from_environment(): pass\n")
    restoration = scripts / "dflash_construction_lifecycle.py"
    restoration.write_text("")
    calls = []
    lifecycle = SimpleNamespace(__file__=str(restoration))

    def restore(path):
        calls.append(path)
        if fault == "restore":
            raise RuntimeError("restoration failed")

    lifecycle.restore_owned_sources = restore
    monkeypatch.setattr(m.importlib, "import_module", lambda name: lifecycle)
    monkeypatch.setattr(m, "subreaper", lambda *_: 0)
    monkeypatch.setattr(m, "descendants", lambda *_: {})
    monkeypatch.setattr(m, "gpu_idle", lambda *_: {"fixture": True})
    output = tmp_path / "output"
    output.mkdir()
    started = time.monotonic()
    if fault:
        with pytest.raises((RuntimeError, ValueError)):
            m.run_child(stage, output, started)
    else:
        result = m.run_child(stage, output, started)
        assert result["deadline"] == started + 750
        assert result["collection_complete"] is True
    assert calls == [output / "runtime"]
    assert not list(stage.rglob("*.pyc"))
    assert (output / "process-cleanup.json").is_file()
