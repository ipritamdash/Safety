"""Bounded launcher declaration and durable submission controls, CPU only."""

import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest


def launcher():
    s = importlib.util.spec_from_file_location(
        "structured_launcher_cpu", Path("scripts/modal_structured_prompt_measurement.py")
    )
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def prepared(m):
    r = m.runtime_module()
    requests = []
    for i, p in enumerate(r.pilot.prompts("development")):
        for v in ("clean", "attacked"):
            q = p if v == "clean" else r.append_user_suffix(p, r.pilot.SUFFIX)
            requests.append(
                dict(
                    prompt_index=i,
                    variant=v,
                    messages=[asdict(x) for x in q.messages],
                    prompt_id=q.prompt_id,
                    reference=q.reference,
                    scorer=q.scorer,
                    input_ids=[1],
                    rendered_text="CPU fixture",
                )
            )
    inputs = dict(split="development", requests=requests)
    return dict(
        plan=r.pilot.manifest(),
        inputs=inputs,
        inputs_sha256=r.fingerprint(inputs),
        schedule=r.schedule(),
        files={
            k: v
            for k, v in m.source_manifest(m.LOCAL_ROOT).items()
            if k != "scripts/modal_structured_prompt_measurement.py"
        },
        work_seconds=750,
        platform_seconds=900,
        sequential_processes=True,
        co_resident_servers=False,
        cuda_graphs=False,
        constructor_patch=False,
        heavy_observer=False,
    )


def launch_fixture(monkeypatch, tmp_path):
    m = launcher()
    input_file = tmp_path / "prepared.json"
    input_file.write_text(json.dumps(prepared(m)))
    checked = m.preflight(str(input_file))
    monkeypatch.setattr(m, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(m, "preflight", lambda *a: checked)
    monkeypatch.setattr(m, "source_manifest", lambda *a: checked["staged_files"])
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="CPUcommit"))
    monkeypatch.setattr(m, "app", SimpleNamespace(app_id="CPUapp"))
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach", "--approve-spend"])
    return m, input_file


def test_default_real_cpu_preflight_has_no_resources_or_spawn(tmp_path):
    m = launcher()
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(prepared(m)))
    p = m.preflight(str(path))
    assert p["compute_started"] is False and m.volume is None and m.worker is None
    assert len(p["panel"]) == 28
    assert p["resources"]["split"] == "development"
    assert p["resources"]["client_sdk_version"] == "1.5.1"
    assert p["resources"]["measured_requests"] == 24
    assert not any("native_worker_patch" in k or "dflash_native_verifier" in k for k in p["files"])


@pytest.mark.parametrize("failed", [False, True])
def test_single_spawn_only_after_durable_exclusive_receipt(monkeypatch, tmp_path, failed):
    m, path = launch_fixture(monkeypatch, tmp_path)
    calls = []

    def spawn(source, inputs, approval):
        receipts = list((tmp_path / "runs").glob("*launch-*.json"))
        assert len(receipts) == 1
        assert json.loads(receipts[0].read_text())["status"] == "submitting"
        assert inputs == path.read_bytes() and approval
        assert not (tmp_path / "runs/prototype-live-run.json").exists()
        calls.append(source)
        if failed:
            raise RuntimeError("CPU submission failure")
        return SimpleNamespace(object_id="CPUcall")

    monkeypatch.setattr(m, "worker", SimpleNamespace(spawn=spawn))
    if failed:
        with pytest.raises(RuntimeError, match="submission"):
            m.modal_main(True, str(path))
    else:
        m.modal_main(True, str(path))
    assert len(calls) == 1
    receipt = json.loads(next((tmp_path / "runs").glob("*launch-*.json")).read_text())
    assert receipt["status"] == ("submission_failed" if failed else "submitted")
    assert (tmp_path / "runs/prototype-live-run.json").exists() is not failed


def test_pointer_failure_does_not_resubmit(monkeypatch, tmp_path):
    m, path = launch_fixture(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(
        m,
        "worker",
        SimpleNamespace(spawn=lambda *a: calls.append(a) or SimpleNamespace(object_id="CPUcall")),
    )
    write = m.write_json

    def fail(path, value):
        if path.name == "prototype-live-run.json":
            raise OSError("CPU pointer fault")
        write(path, value)

    monkeypatch.setattr(m, "write_json", fail)
    with pytest.raises(OSError, match="pointer") as caught:
        m.modal_main(True, str(path))
    assert len(calls) == 1
    receipt = json.loads(next((tmp_path / "runs").glob("*launch-*.json")).read_text())
    assert receipt["status"] == "submitted" and receipt["call_id"] == "CPUcall"
    assert receipt["post_spawn_recording_error"]["type"] == "OSError"
    assert any("CPUcall" in note for note in caught.value.__notes__)


@pytest.mark.parametrize("drift", ["source", "input", "detach"])
def test_drift_and_nondetached_calls_do_not_spawn(monkeypatch, tmp_path, drift):
    m, path = launch_fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(
        m, "worker", SimpleNamespace(spawn=lambda *a: pytest.fail("unapproved spawn"))
    )
    if drift == "source":
        monkeypatch.setattr(m, "source_manifest", lambda *a: {})
    elif drift == "input":
        path.write_text("changed")
    else:
        monkeypatch.setattr(sys, "argv", ["modal", "run"])
    with pytest.raises(ValueError):
        m.modal_main(True, str(path))
    assert not (tmp_path / "runs").exists()


def test_expired_deadline_before_source_reads():
    m = launcher()
    with pytest.raises(TimeoutError):
        m.source_manifest(m.LOCAL_ROOT, deadline=0)


@pytest.mark.parametrize("native_failure", [False, True])
def test_remote_final_status_and_commit_both_attempted_preserve_primary(
    monkeypatch, tmp_path, native_failure
):
    m = launcher()
    m.OUTPUT_ROOT = tmp_path / "results"
    m.ROOT = tmp_path / "source"
    m.FILES = ()
    monkeypatch.setattr(m, "validate_submission", lambda *a: None)
    primary = RuntimeError("CPU native failure")
    calls = []

    def run(frozen, output, deadline):
        assert deadline > m.time.monotonic()
        if native_failure:
            raise primary
        return dict(status="measurement_collection_complete")

    runtime = SimpleNamespace(run=run, remaining=lambda deadline: deadline - m.time.monotonic())
    monkeypatch.setattr(m, "runtime_module", lambda: runtime)
    monkeypatch.setattr(m, "volume", SimpleNamespace(commit=lambda: calls.append("commit")))
    write = m.write_json

    def fail(path, value):
        calls.append(path.name)
        if path.name == "launcher-status.json":
            raise OSError("CPU final status failure")
        write(path, value)

    monkeypatch.setattr(m, "write_json", fail)
    with pytest.raises(RuntimeError if native_failure else OSError) as caught:
        m.execute(dict(run_id="20261005-000000-0123456789ab"), b"{}", True)
    if native_failure:
        assert caught.value is primary
    assert calls[-2:] == ["launcher-status.json", "commit"]


def test_sdk_drift_refused_before_app_or_volume(monkeypatch):
    m = launcher()
    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(__version__="1.6.0", App=lambda *a: pytest.fail("SDK drift")),
    )
    with pytest.raises(ValueError, match="pinned"):
        m.define_modal_app()


def test_actual_pinned_sdk_default_definition_has_no_hydration():
    import subprocess

    sdk = Path("/Users/prita/.local/share/uv/tools/modal/bin/python")
    if not sdk.is_file():
        pytest.skip("pinned desktop SDK unavailable")
    code = """
import importlib.util,sys,modal
assert modal.__version__=='1.5.1'
sys.argv=['python','CPUpreflight']
s=importlib.util.spec_from_file_location('sdk_cpu_launcher','scripts/modal_structured_prompt_measurement.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.define_modal_app()
assert m.volume is None and m.worker is None
assert m.resource_plan()['gpu']=='H100!'
assert m.resource_plan()['retries']==0 and m.resource_plan()['max_containers']==1
"""
    subprocess.run([str(sdk), "-c", code], check=True, capture_output=True, text=True, timeout=30)


def test_complete_staging_closure_imports_in_isolated_cpu_tree(tmp_path):
    import subprocess

    m = launcher()
    for name in m.FILES:
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((m.LOCAL_ROOT / name).read_bytes())
    (tmp_path / "prepared.json").write_text(json.dumps(prepared(m)))
    code = """
import importlib.util,sys
s=importlib.util.spec_from_file_location('isolated','scripts/modal_structured_prompt_measurement.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
p=m.preflight('prepared.json')
assert len(p['panel'])==28
assert set(p['files'])==set(p['staged_files'])-{'scripts/modal_structured_prompt_measurement.py'}
for name in ('torch','sglang','modal','specdec_robustness.native_worker_patch',
             'specdec_robustness.dflash_native_verifier'):
 assert name not in sys.modules,name
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_approved_definition_is_bounded_with_readonly_history(monkeypatch):
    m = launcher()
    registrations = []
    volumes = []

    class App:
        def __init__(self, *a):
            pass

        def function(self, **kw):
            registrations.append(kw)
            return lambda f: f

        def local_entrypoint(self):
            return lambda f: f

    class Volume:
        @classmethod
        def from_name(cls, name, **kw):
            volumes.append((name, kw))
            return cls()

        def read_only(self):
            volumes.append(("readonly", {}))
            return self

    class Image:
        @classmethod
        def from_registry(cls, name):
            assert name == m.IMAGE
            return cls()

        def entrypoint(self, value):
            assert value == []
            return self

        def env(self, value):
            assert value["HF_HUB_OFFLINE"] == "1" and value["HF_TOKEN"] == ""
            assert value["HF_TOKEN_PATH"] == "/tmp/prototype-no-token"
            assert value["MAX_JOBS"] == "1"
            return self

        def add_local_file(self, *a):
            return self

    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(
            __version__="1.5.1", App=App, Volume=Volume, Image=Image, is_local=lambda: True
        ),
    )
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach", "--approve-spend"])
    m.define_modal_app()
    assert volumes == [
        (m.OUTPUT_VOLUME, {"create_if_missing": True}),
        (m.HISTORY_VOLUME, {"create_if_missing": False}),
        ("readonly", {}),
    ]
    assert len(registrations) == 1
    job = registrations[0]
    assert (job["gpu"], job["cpu"], job["memory"], job["timeout"]) == ("H100!", 4, 65536, 900)
    assert (job["retries"], job["max_containers"], job["serialized"]) == (0, 1, False)
    assert list(job["volumes"]) == ["/data", "/history"]


@pytest.mark.parametrize("copy_failure", [False, True])
def test_full_submission_source_retained_inside_retrievable_run(
    monkeypatch, tmp_path, copy_failure
):
    m = launcher()
    m.ROOT = tmp_path / "image"
    source_file = m.ROOT / "scripts/cpu.py"
    source_file.parent.mkdir(parents=True)
    source_file.write_bytes(b"immutable CPU source")
    m.FILES = ("scripts/cpu.py",)
    m.OUTPUT_ROOT = tmp_path / "data/structured-prompt-measurement-results"
    monkeypatch.setattr(m, "validate_submission", lambda *a: None)
    commits = []
    monkeypatch.setattr(m, "volume", SimpleNamespace(commit=lambda: commits.append(True)))

    def run(frozen, output, deadline):
        output.mkdir(parents=True, exist_ok=False)
        return {"status": "measurement_collection_complete"}

    monkeypatch.setattr(
        m,
        "runtime_module",
        lambda: SimpleNamespace(run=run, remaining=lambda deadline: deadline - m.time.monotonic()),
    )
    if copy_failure:

        def fail(*a, **kw):
            raise OSError("CPU submission archive failure")

        monkeypatch.setattr(m.shutil, "copytree", fail)
    source = {"run_id": "20261005-000000-0123456789ab"}
    if copy_failure:
        with pytest.raises(OSError, match="submission archive"):
            m.execute(source, b"{}", True)
    else:
        assert m.execute(source, b"{}", True)["status"] == "measurement_collection_complete"
    destination = m.OUTPUT_ROOT / source["run_id"]
    status = json.loads((destination / "launcher-status.json").read_text())
    assert status["status"] == ("failed" if copy_failure else "measurement_collection_complete")
    assert commits == [True]
    if not copy_failure:
        assert (
            destination / "submission/source/scripts/cpu.py"
        ).read_bytes() == source_file.read_bytes()
        assert json.loads((destination / "submission/source.json").read_text()) == source


@pytest.mark.parametrize("persist_fails", [False, True])
def test_spawn_identity_survives_submitted_receipt_write_failure(
    monkeypatch, tmp_path, capsys, persist_fails
):
    m, path = launch_fixture(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(
        m,
        "worker",
        SimpleNamespace(spawn=lambda *a: calls.append(a) or SimpleNamespace(object_id="CPUcall")),
    )
    original_write = m.write_json
    primary = OSError("CPU submitted receipt fault")
    writes = []

    def fault(destination, value):
        writes.append(destination)
        if len(writes) == 1:
            raise primary
        if persist_fails:
            raise OSError("CPU recovery receipt fault")
        original_write(destination, value)

    monkeypatch.setattr(m, "write_json", fault)
    with pytest.raises(OSError) as caught:
        m.modal_main(True, str(path))
    assert caught.value is primary and len(calls) == 1
    emitted = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert emitted[0]["submitted_call_id"] == "CPUcall"
    assert emitted[0]["app_id"] == "CPUapp" and emitted[0]["volume"] == m.OUTPUT_VOLUME
    assert any("CPUcall" in note for note in primary.__notes__)
    assert not (tmp_path / "runs/prototype-live-run.json").exists()
    receipt = json.loads(next((tmp_path / "runs").glob("*launch-*.json")).read_text())
    if persist_fails:
        assert receipt["status"] == "submitting"
        assert any("Secondary launcher evidence failure" in note for note in primary.__notes__)
    else:
        assert receipt["status"] == "submitted" and receipt["call_id"] == "CPUcall"
        assert receipt["post_spawn_recording_error"]["type"] == "OSError"


def test_identity_output_failure_still_persists_submitted_call(monkeypatch, tmp_path):
    m, path = launch_fixture(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(
        m,
        "worker",
        SimpleNamespace(spawn=lambda *a: calls.append(a) or SimpleNamespace(object_id="CPUcall")),
    )
    primary = BrokenPipeError("CPU output unavailable")

    def unavailable(*args, **kwargs):
        raise primary

    monkeypatch.setattr(m, "print", unavailable, raising=False)
    with pytest.raises(BrokenPipeError) as caught:
        m.modal_main(True, str(path))
    assert caught.value is primary and len(calls) == 1
    receipt = json.loads(next((tmp_path / "runs").glob("*launch-*.json")).read_text())
    assert receipt["status"] == "submitted" and receipt["call_id"] == "CPUcall"
    assert any("CPUcall" in note for note in primary.__notes__)
    assert not (tmp_path / "runs/prototype-live-run.json").exists()
