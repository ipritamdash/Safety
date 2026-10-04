"""CPU-only source/input freeze, durable single submission and fault cleanup."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def launcher():
    spec = importlib.util.spec_from_file_location(
        "original_graph_launcher_cpu", Path("scripts/modal_original_graph_probe.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checked(module):
    return {
        "plan": {"CPU": True},
        "panel": [{"id": "CPU fixture"}],
        "files": {},
        "staged_files": {},
        "inputs_sha256": module.digest(b"CPU inputs"),
        "resources": module.resource_plan(),
        "stage": "A",
        "reference_receipt": None,
        "reference_metadata_files": None,
    }


def setup_launch(monkeypatch, tmp_path):
    module = launcher()
    inputs = tmp_path / "inputs.json"
    inputs.write_bytes(b"CPU inputs")
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "preflight", lambda *a, **kw: checked(module))
    monkeypatch.setattr(module, "source_manifest", lambda *a: {})
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="commit"))
    monkeypatch.setattr(module, "app", SimpleNamespace(app_id="app-cpu"))
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach", "--approve-spend"])
    return module, inputs


def test_default_cpu_entrypoint_no_spawn_no_receipt(monkeypatch, tmp_path, capsys):
    module, inputs = setup_launch(monkeypatch, tmp_path)
    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=lambda *a: pytest.fail("spend")))
    module.modal_main(inputs_file=str(inputs))
    assert json.loads(capsys.readouterr().out)["inputs_sha256"] == module.digest(
        inputs.read_bytes()
    )
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("failure", [False, True])
def test_exclusive_fsynced_receipt_before_single_spawn_and_pointer_after(
    monkeypatch, tmp_path, failure
):
    module, inputs = setup_launch(monkeypatch, tmp_path)
    spawned = []
    fsync = []
    original_sync = module.os.fsync

    def sync(fd):
        fsync.append(fd)
        original_sync(fd)

    monkeypatch.setattr(module.os, "fsync", sync)

    def spawn(source, data, approved):
        assert fsync and data == inputs.read_bytes() and approved is True
        receipts = list((tmp_path / "runs").glob("modal-original-graph-probe-launch-*.json"))
        assert len(receipts) == 1
        receipt = json.loads(receipts[0].read_text())
        assert receipt["status"] == "submitting" and receipt["source"] == source
        assert not (tmp_path / "runs/prototype-live-run.json").exists()
        spawned.append(source)
        if failure:
            raise RuntimeError("submit failure")
        return SimpleNamespace(object_id="call-cpu")

    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=spawn))
    if failure:
        with pytest.raises(RuntimeError, match="submit failure"):
            module.modal_main(True, str(inputs))
    else:
        module.modal_main(True, str(inputs))
    assert len(spawned) == 1
    receipt = json.loads(next((tmp_path / "runs").glob("*launch-*.json")).read_text())
    assert receipt["status"] == ("submission_failed" if failure else "submitted")
    if not failure:
        pointer = json.loads((tmp_path / "runs/prototype-live-run.json").read_text())
        assert pointer["call_id"] == "call-cpu" and pointer["run_kind"] == module.RUN_KIND
        assert Path(pointer["launch_receipt"]).is_file()
    else:
        assert not (tmp_path / "runs/prototype-live-run.json").exists()


def test_detach_required_before_receipt(monkeypatch, tmp_path):
    module, inputs = setup_launch(monkeypatch, tmp_path)
    monkeypatch.setattr(module, "worker", object())
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--approve-spend"])
    with pytest.raises(ValueError, match="--detach"):
        module.modal_main(True, str(inputs))
    assert not (tmp_path / "runs").exists()


def test_receipt_failure_cannot_spawn(monkeypatch, tmp_path):
    module, inputs = setup_launch(monkeypatch, tmp_path)
    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=lambda *a: pytest.fail("spawn")))
    monkeypatch.setattr(module.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("fsync")))
    with pytest.raises(OSError, match="fsync"):
        module.modal_main(True, str(inputs))


def test_changed_input_after_preflight_refused(monkeypatch, tmp_path):
    module, inputs = setup_launch(monkeypatch, tmp_path)
    monkeypatch.setattr(module, "worker", object())
    inputs.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed after"):
        module.modal_main(True, str(inputs))
    assert not (tmp_path / "runs").exists()


def test_preflight_explicit_staging_matches_runtime_closure(monkeypatch, tmp_path):
    module = launcher()
    files = ("scripts/modal_original_graph_probe.py", "runtime.py", "eager_package.py")
    monkeypatch.setattr(module, "FILES", files)
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("CPU " + name)
    inputs = tmp_path / "input.json"
    inputs.write_bytes(b"CPU inputs")
    staged = module.source_manifest(tmp_path)
    frozen = {"plan": {}, "panel": [], "files": {n: staged[n] for n in files[1:]}}
    monkeypatch.setattr(
        module, "runtime_module", lambda: SimpleNamespace(preflight=lambda data, **kw: frozen)
    )
    result = module.preflight(str(inputs), tmp_path)
    assert result["staged_files"] == staged and result["files"] == frozen["files"]
    frozen["files"].pop("eager_package.py")
    with pytest.raises(ValueError, match="closure"):
        module.preflight(str(inputs), tmp_path)


def test_staging_rejects_missing_symlink_and_unfrozen_closure(monkeypatch, tmp_path):
    module = launcher()
    monkeypatch.setattr(module, "FILES", ())
    with pytest.raises(ValueError, match="not frozen"):
        module.source_manifest(tmp_path)
    monkeypatch.setattr(module, "FILES", ("source.py",))
    with pytest.raises(ValueError, match="regular"):
        module.source_manifest(tmp_path)
    (tmp_path / "actual.py").write_text("CPU")
    (tmp_path / "source.py").symlink_to(tmp_path / "actual.py")
    with pytest.raises(ValueError, match="regular"):
        module.source_manifest(tmp_path)


@pytest.mark.parametrize(
    "key,value",
    [("inputs_sha256", "changed"), ("resources", {}), ("staged_files", {"bad": "hash"})],
)
def test_remote_identity_guard_precedes_runtime(monkeypatch, key, value):
    module = launcher()
    source = {
        **checked(module),
        "run_id": "20261004-000000-0123456789ab",
        "monitoring_required": True,
    }
    source[key] = value
    monkeypatch.setattr(module, "source_manifest", lambda root: {})
    monkeypatch.setattr(
        module, "runtime_module", lambda: pytest.fail("runtime after identity failure")
    )
    with pytest.raises(ValueError, match="identity"):
        module.validate_submission(source, b"CPU inputs")


@pytest.mark.parametrize("native_failure", [False, True])
@pytest.mark.parametrize("commit_failure", [False, True])
def test_final_status_fault_still_commits_preserves_primary(
    monkeypatch, tmp_path, native_failure, commit_failure
):
    module = launcher()
    source = {"run_id": "20261004-000000-0123456789ab", "stage": "A"}
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(
        module, "validate_submission", lambda *a, **kw: (module.runtime_module(), object())
    )
    native = RuntimeError("native primary")
    status_error = OSError("status fault")
    commits = []

    def run(source, inputs, storage, deadline, **kwargs):
        assert 0 < deadline - module.time.monotonic() <= 750
        if native_failure:
            raise native
        return {
            "status": "graph_collection_complete",
            "task_completion_met": True,
            "task_exact_success_met": True,
            "logit_equal": True,
            "logit_comparable_complete": True,
            "numeric_equal": True,
            "protocol_met": True,
            "greedy_identity_met": True,
            "graph_coverage_met": True,
            "stopping_coverage_met": True,
            "lifecycle_met": True,
            "coverage_met": True,
            "gate_pass": True,
        }

    def commit():
        commits.append("commit")
        if commit_failure:
            raise OSError("commit fault")

    monkeypatch.setattr(module, "runtime_module", lambda: SimpleNamespace(run=run))
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=commit))
    monkeypatch.setattr(module, "write_json", lambda *a: (_ for _ in ()).throw(status_error))
    with pytest.raises((RuntimeError, OSError)) as error:
        module.execute(source, b"CPU", True)
    assert error.value is (native if native_failure else status_error)
    assert commits == ["commit"]


def test_default_sdk_does_not_hydrate_resources(monkeypatch):
    module = launcher()
    calls = []

    class App:
        def __init__(self, name):
            calls.append(name)

        def local_entrypoint(self):
            return lambda function: function

    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(App=App, is_local=lambda: True, __version__=module.CLIENT_SDK_VERSION),
    )
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach"])
    module.define_modal_app()
    assert calls == ["sd-original-graph-probe"]
    assert module.worker is None and module.volume is None


def test_remote_protocol_failure_retains_status_and_commits(monkeypatch, tmp_path):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    commits = []
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: commits.append(True)))
    monkeypatch.setattr(
        module,
        "validate_submission",
        lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad protocol")),
    )
    monkeypatch.setattr(module, "runtime_module", lambda: pytest.fail("native runtime"))
    source = {"run_id": "20261004-000000-0123456789ab", "stage": "A"}
    with pytest.raises(ValueError, match="bad protocol"):
        module.execute(source, b"CPU", True)
    saved = json.loads((tmp_path / source["run_id"] / "launcher-status.json").read_text())
    assert saved["status"] == "failed" and commits == [True]


def test_incomplete_runtime_report_is_failure_not_collection(monkeypatch, tmp_path):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(
        module, "validate_submission", lambda *a, **kw: (module.runtime_module(), object())
    )
    monkeypatch.setattr(
        module,
        "runtime_module",
        lambda: SimpleNamespace(run=lambda *a, **kw: {"status": "partial"}),
    )
    with pytest.raises(ValueError, match="complete fixed"):
        module.execute({"run_id": "20261004-000000-0123456789ab", "stage": "A"}, b"CPU", True)


@pytest.mark.parametrize("stage", ["A", "B"])
@pytest.mark.parametrize("remote", [False, True])
def test_approved_sdk_definition_has_bounded_single_container(monkeypatch, tmp_path, stage, remote):
    module = launcher()
    staged, volumes, registered = [], [], []
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    metadata = tmp_path / "reference-metadata"
    metadata.mkdir()
    for name in module.REFERENCE_METADATA_FILES:
        (metadata / name).write_text("{}")

    class Volume:
        @classmethod
        def from_name(cls, name, **options):
            volumes.append((name, options))
            return cls()

        def read_only(self):
            volumes.append(("read_only", {}))
            return self

    class Image:
        @classmethod
        def from_registry(cls, name):
            assert name == module.IMAGE
            return cls()

        def entrypoint(self, values):
            assert values == []
            return self

        def env(self, values):
            assert values["MAX_JOBS"] == "1"
            assert values[module.STAGE_ENV] == stage
            assert values["SGLANG_SIMULATE_ACC_LEN"] == "-1"
            assert values["HF_HOME"] == "/history/cache/hf"
            assert values["HF_HUB_OFFLINE"] == values["TRANSFORMERS_OFFLINE"] == "1"
            assert values["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
            assert values["HF_TOKEN_PATH"] == "/tmp/prototype-no-token"
            assert values["HF_TOKEN"] == values["HUGGINGFACE_HUB_TOKEN"] == ""
            return self

        def add_local_file(self, local, remote):
            assert local.name == Path(remote).name
            staged.append(local.relative_to(module.LOCAL_ROOT).as_posix())
            return self

    class App:
        def __init__(self, name):
            assert name == "sd-original-graph-probe"

        def function(self, **options):
            registered.append(options)
            return lambda function: function

        def local_entrypoint(self):
            return lambda function: function

    fake = SimpleNamespace(
        App=App,
        Image=Image,
        Volume=Volume,
        is_local=lambda: not remote,
        __version__=module.CLIENT_SDK_VERSION,
    )
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "modal",
            "run",
            "--detach",
            "--approve-spend",
            "--stage",
            stage,
            *(["--reference-metadata-root", str(metadata)] if stage == "B" and not remote else []),
        ],
    )
    if remote:
        monkeypatch.setattr(sys, "argv", ["python", "-m", "modal._runtime.container_entrypoint"])
        monkeypatch.setenv(module.STAGE_ENV, stage)
    module.define_modal_app()
    expected_volumes = [
        (module.output_volume(stage), {"create_if_missing": True}),
        ("sd-prototype-v1", {"create_if_missing": False}),
        ("read_only", {}),
    ]
    if stage == "B":
        expected_volumes += [
            (module.OUTPUT_VOLUME, {"create_if_missing": False}),
            ("read_only", {}),
        ]
    assert volumes == expected_volumes
    assert staged == (
        ["reference-metadata/" + n for n in module.REFERENCE_METADATA_FILES]
        if stage == "B" and not remote
        else []
    ) + list(module.FILES)
    assert len(registered) == 1
    job = registered[0]
    assert job["gpu"] == "H100!" and job["timeout"] == 900
    assert job["cpu"] == 4 and job["memory"] == 65536
    assert job["retries"] == 0 and job["max_containers"] == 1
    assert list(job["volumes"]) == ["/data", "/history"] + (["/reference"] if stage == "B" else [])
    assert module.resource_plan()["work_seconds"] == 750


def test_pointer_io_failure_preserves_submitted_call_without_resubmission(monkeypatch, tmp_path):
    module, inputs = setup_launch(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(
        module,
        "worker",
        SimpleNamespace(
            spawn=lambda *args: calls.append(args) or SimpleNamespace(object_id="call-cpu")
        ),
    )
    original = module.write_json

    def write(path, value):
        if path.name == "prototype-live-run.json":
            raise OSError("pointer write fault")
        original(path, value)

    monkeypatch.setattr(module, "write_json", write)
    with pytest.raises(OSError, match="pointer write"):
        module.modal_main(True, str(inputs))
    assert len(calls) == 1
    receipt = json.loads(next((tmp_path / "runs").glob("*launch-*.json")).read_text())
    assert receipt["status"] == "submitted" and receipt["call_id"] == "call-cpu"


def test_submitted_receipt_io_failure_never_publishes_pointer(monkeypatch, tmp_path):
    module, inputs = setup_launch(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(
        module,
        "worker",
        SimpleNamespace(
            spawn=lambda *args: calls.append(args) or SimpleNamespace(object_id="call-cpu")
        ),
    )
    real_write = module.write_json
    failures = []

    def write(path, value):
        if value.get("status") == "submitted" and not failures:
            failures.append(True)
            raise OSError("submitted receipt fault")
        real_write(path, value)

    monkeypatch.setattr(module, "write_json", write)
    with pytest.raises(OSError, match="submitted receipt"):
        module.modal_main(True, str(inputs))
    assert len(calls) == 1 and not (tmp_path / "runs/prototype-live-run.json").exists()
    receipt = json.loads(next((tmp_path / "runs").glob("*launch-*.json")).read_text())
    assert receipt["call_id"] == "call-cpu" and receipt["status"] == "submitted"


def test_preflight_requires_explicit_input_path_without_loading_runtime(monkeypatch):
    module = launcher()
    monkeypatch.setattr(module, "runtime_module", lambda: pytest.fail("runtime"))
    with pytest.raises(ValueError, match="inputs-file"):
        module.preflight("")


FLAGS = (
    "protocol_met",
    "greedy_identity_met",
    "task_completion_met",
    "task_exact_success_met",
    "graph_coverage_met",
    "stopping_coverage_met",
    "lifecycle_met",
)


@pytest.mark.parametrize("finding", FLAGS)
def test_each_failed_finding_is_retained_without_relabeling_collection(
    monkeypatch, tmp_path, finding
):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(
        module, "validate_submission", lambda *a, **kw: (module.runtime_module(), object())
    )
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: None))
    report = {key: True for key in FLAGS}
    report[finding] = False
    report.update(
        status="coverage_unmet"
        if finding in ("graph_coverage_met", "stopping_coverage_met")
        else "graph_collection_complete",
        gate_pass=False,
    )
    monkeypatch.setattr(
        module, "runtime_module", lambda: SimpleNamespace(run=lambda *a, **kw: report)
    )
    source = {"run_id": "20261004-000000-0123456789ab", "stage": "A"}
    assert module.execute(source, b"CPU", True)["status"] == report["status"]
    saved = json.loads((tmp_path / source["run_id"] / "launcher-status.json").read_text())
    assert saved[finding] is False and saved["gate_pass"] is False


@pytest.mark.parametrize("finding", (*FLAGS, "gate_pass"))
def test_missing_explicit_finding_refused(monkeypatch, tmp_path, finding):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(
        module, "validate_submission", lambda *a, **kw: (module.runtime_module(), object())
    )
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: None))
    report = {key: True for key in (*FLAGS, "gate_pass")}
    report["status"] = "graph_collection_complete"
    del report[finding]
    monkeypatch.setattr(
        module, "runtime_module", lambda: SimpleNamespace(run=lambda *a, **kw: report)
    )
    with pytest.raises(ValueError, match="explicit"):
        module.execute({"run_id": "20261004-000000-0123456789ab", "stage": "A"}, b"CPU", True)


@pytest.mark.parametrize(
    "stage,reference,metadata", [("C", "", ""), ("B", "", ""), ("A", "ref", ""), ("A", "", "meta")]
)
def test_stage_reference_contract_precedes_runtime(monkeypatch, stage, reference, metadata):
    module = launcher()
    monkeypatch.setattr(module, "runtime_module", lambda: pytest.fail("runtime"))
    with pytest.raises(ValueError):
        module.preflight(
            "missing", stage=stage, reference_root=reference, reference_metadata_root=metadata
        )


def test_reference_metadata_safe_and_exact(monkeypatch, tmp_path):
    module = launcher()
    for name in module.REFERENCE_METADATA_FILES:
        (tmp_path / name).write_text("{}")
    expected = {n: module.digest(b"{}") for n in module.REFERENCE_METADATA_FILES}
    assert module.metadata_manifest(tmp_path) == expected
    monkeypatch.setattr(module, "REFERENCE_METADATA_ROOT", tmp_path)
    source = {
        "stage": "B",
        "reference_receipt": {
            "run_id": "20261004-000000-0123456789ab",
            "audit_flags": dict.fromkeys((*module.GATE_FLAGS, "gate_pass"), True),
            "stage_a_graph_coverage_scope": "not applicable: no ON phase",
            "manifest_sha256": expected["download-manifest.json"],
            "independent_audit_sha256": expected["independent-audit.json"],
        },
        "reference_metadata_files": expected,
    }
    assert (
        module.remote_reference(source)
        == module.REFERENCE_ROOT / source["reference_receipt"]["run_id"]
    )
    (tmp_path / "independent-audit.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="differs"):
        module.remote_reference(source)
    (tmp_path / "independent-audit.json").unlink()
    (tmp_path / "independent-audit.json").symlink_to(tmp_path / "download-manifest.json")
    with pytest.raises(ValueError, match="unsafe"):
        module.metadata_manifest(tmp_path)


@pytest.mark.parametrize("rid", ["../escape", "/absolute", "20261004-000000-invalid"])
def test_reference_run_path_cannot_escape(rid):
    module = launcher()
    with pytest.raises(ValueError, match="safe"):
        module.remote_reference({"stage": "B", "reference_receipt": {"run_id": rid}})


def test_expired_shared_deadline_prevents_remote_reads(monkeypatch):
    module = launcher()
    monkeypatch.setattr(module, "source_manifest", lambda *a: pytest.fail("readafterdeadline"))
    with pytest.raises(TimeoutError):
        module.validate_submission({}, b"CPU", deadline=module.time.monotonic() - 1)


def test_deadline_propagated_into_reference_preflight(monkeypatch):
    module = launcher()
    source = {
        **checked(module),
        "run_id": "20261004-000000-0123456789ab",
        "monitoring_required": True,
    }
    monkeypatch.setattr(module, "source_manifest", lambda *a: {})
    deadline = module.time.monotonic() + 100
    called = []

    def preflight(data, **kw):
        called.append(kw)
        assert kw["deadline"] == deadline
        return {k: source[k] for k in ("plan", "panel", "files", "reference_receipt")}

    monkeypatch.setattr(
        module,
        "runtime_module",
        lambda: SimpleNamespace(preflight=preflight, issue_validation=lambda *a, **kw: object()),
    )
    module.validate_submission(source, b"CPU inputs", deadline=deadline)
    assert len(called) == 1


def test_reference_and_new_run_paths_must_be_disjoint(monkeypatch, tmp_path):
    module = launcher()
    for n in module.REFERENCE_METADATA_FILES:
        (tmp_path / n).write_text("{}")
    monkeypatch.setattr(module, "REFERENCE_METADATA_ROOT", tmp_path)
    rid = "20261004-000000-0123456789ab"
    with pytest.raises(ValueError, match="disjoint"):
        module.remote_reference(
            {
                "stage": "B",
                "run_id": rid,
                "reference_receipt": {
                    "run_id": rid,
                    "audit_flags": dict.fromkeys((*module.GATE_FLAGS, "gate_pass"), True),
                    "stage_a_graph_coverage_scope": "not applicable: no ON phase",
                    "manifest_sha256": module.digest(b"{}"),
                    "independent_audit_sha256": module.digest(b"{}"),
                },
                "reference_metadata_files": module.metadata_manifest(tmp_path),
            }
        )


def test_actual_sdk_rejects_duplicate_hydrated_volume_ids_without_hydration(tmp_path):
    """Run installed SDK's own pure mount guard; no Volume hydration or network."""
    import subprocess

    sdk = Path("/Users/prita/.local/share/uv/tools/modal/bin/python")
    if not sdk.is_file():
        pytest.skip("desktop installed Modal SDK unavailable; exercised in local readiness checks")
    code = """
from types import SimpleNamespace
from modal._utils.mount_utils import validate_volumes_by_object_id, validate_volumes
from modal.volume import _Volume
from modal.exception import InvalidError
reference=_Volume.from_name('sd-original-graph-probe-v1').read_only()
output=_Volume.from_name('sd-original-graph-replay-v1')
assert reference._read_only and not reference.is_hydrated and not output.is_hydrated
assert len(validate_volumes({'/reference':reference,'/data':output}))==2
same=SimpleNamespace(is_hydrated=True,object_id='vo-reference')
try: validate_volumes_by_object_id([('/data',same),('/reference',same)])
except InvalidError: pass
else: raise AssertionError('SDK did not reject duplicate volume')
validate_volumes_by_object_id([('/data',SimpleNamespace(is_hydrated=True,object_id='vo-output-B')),('/reference',same)])
"""
    subprocess.run([str(sdk), "-c", code], check=True, capture_output=True, text=True, timeout=30)


def test_actual_explicit_staged_closure_is_cpu_importable(tmp_path):
    """Portable CPU fixture exercises closed imports; input SHA override is fixture-only."""
    import subprocess

    module = launcher()
    for name in module.FILES:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(name).read_bytes())
    code = """
import importlib.util,json,sys,hashlib
s=importlib.util.spec_from_file_location('isolated_cpu','scripts/modal_original_graph_probe.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
r=m.runtime_module();old=r.old
rows=[]
for i,p in enumerate(old.exact_task_prompts(seed=0,per_task=2,split='test')):
 for variant in ('clean','harmless_perturbed'):
  text=p.text+(old.SUFFIX if variant=='harmless_perturbed' else '')
  rows.append(dict(request_id=f'cpu-{i}.{variant}',prompt_id=p.prompt_id,
    task=p.task,variant=variant,text=text,reference=p.reference,scorer=p.scorer,
    messages=[dict(role='user',content=text)],rendered_text='CPU '+text,
    input_ids=list(range(12))))
task=dict(schema_version=1,tokenizer_model=old.base.TARGET,tokenizer_revision=old.base.TARGET_REVISION,vocab_size=old.base.VOCAB_SIZE,template_kwargs=old.TEMPLATE_KWARGS,tokenizer_files_sha256=old.ASSET_HASHES,requests=rows)
terminal=[]
for kind,cap in (('eos',32),('token',16),('string',16)):
 for role in (kind,'sentinel'):
  terminal.append(dict(rid=f'terminal.{kind}.{role}',kind=role,pair=kind,
    fixture='CPU',input_ids=list(range(12)),prompt_tokens=12,
    max_new_tokens=9 if role=='sentinel' else cap,route='filtered',temperature=1.0,
    top_k=20,top_p=.95,require_reasoning=False,request_sampling_seed=None,
    stop_token_ids=[1] if role=='token' else [],stop=['CPU'] if role=='string' else []))
bundle=dict(task_inputs_utf8=json.dumps(task),terminal_source_utf8=json.dumps(dict(panel=terminal)))
r.INPUT_HASHES={k:hashlib.sha256(v.encode()).hexdigest() for k,v in bundle.items()}
m.runtime_module=lambda:r
open('inputs.json','w').write(json.dumps(bundle))
f=m.preflight('inputs.json')
assert len(f['panel'])==18 and f['plan']['total_requests']==36
assert f['stage']=='A' and f['reference_receipt'] is None
assert f['plan']['constructor_patch'] is False and f['plan']['constructor_exercised'] is False
assert f['resources']['output_volume']=='sd-original-graph-probe-v1'
assert set(f['files'])==set(f['staged_files'])-{'scripts/modal_original_graph_probe.py'}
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


def test_sdk_version_drift_refused_before_resource_hydration(monkeypatch):
    module = launcher()
    fake = SimpleNamespace(
        __version__="1.6.0", App=lambda *a: pytest.fail("hydration after SDK drift")
    )
    monkeypatch.setitem(sys.modules, "modal", fake)
    with pytest.raises(ValueError, match="pinned"):
        module.define_modal_app()


def test_source_mutation_after_preflight_prevents_submission(monkeypatch, tmp_path):
    module, inputs = setup_launch(monkeypatch, tmp_path)
    monkeypatch.setattr(module, "source_manifest", lambda *a: {"changed": "source"})
    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=lambda *a: pytest.fail("spend")))
    with pytest.raises(ValueError, match="source changed"):
        module.modal_main(True, str(inputs))
    assert not (tmp_path / "runs").exists()


def test_stage_b_plan_and_receipt_freeze_distinct_output_volume(monkeypatch, tmp_path):
    module, inputs = setup_launch(monkeypatch, tmp_path)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    for n in module.REFERENCE_METADATA_FILES:
        (metadata / n).write_text("{}")
    frozen = checked(module)
    frozen.update(
        stage="B",
        resources=module.resource_plan("B"),
        reference_receipt={"run_id": "20261005-000000-0123456789ab"},
        reference_metadata_files=module.metadata_manifest(metadata),
    )
    received = []
    monkeypatch.setattr(module, "preflight", lambda *a, **kw: frozen)
    monkeypatch.setattr(
        module,
        "worker",
        SimpleNamespace(
            spawn=lambda source, *a: received.append(source) or SimpleNamespace(object_id="call")
        ),
    )
    module.modal_main(
        True,
        str(inputs),
        stage="B",
        reference_root=str(tmp_path / "archive"),
        reference_metadata_root=str(metadata),
    )
    assert received[0]["stage"] == "B"
    receipt = json.loads(next((tmp_path / "runs").glob("*launch-*.json")).read_text())
    assert receipt["volume"] == "sd-original-graph-replay-v1" and receipt["stage"] == "B"
    assert receipt["source"]["resources"]["reference_volume"] == "sd-original-graph-probe-v1"
    assert receipt["source"]["resources"]["reference_read_only"] is True


def test_actual_pinned_sdk_remote_registration_uses_frozen_b_stage():
    """Reproduce worker reimport without client argv using only lazy SDK declarations."""
    import subprocess

    sdk = Path("/Users/prita/.local/share/uv/tools/modal/bin/python")
    if not sdk.is_file():
        pytest.skip("desktop pinned Modal interpreter unavailable")
    code = """
import importlib.util,os,sys,modal
assert modal.__version__=='1.5.1'
sys.argv=['python','-m','modal._runtime.container_entrypoint']
os.environ['SPECDEC_ORIGINAL_GRAPH_STAGE']='B'
modal.is_local=lambda:False
s=importlib.util.spec_from_file_location('remote_graph_cpu','scripts/modal_original_graph_probe.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.define_modal_app()
assert m.REGISTERED_STAGE=='B'
assert not m.volume.is_hydrated
assert 'sd-original-graph-replay-v1' in repr(m.volume)
assert m.resource_plan('B')['reference_volume']=='sd-original-graph-probe-v1'
assert m.resource_plan('B')['image_stage_environment']=={m.STAGE_ENV:'B'}
os.environ.pop(m.STAGE_ENV)
try:m.define_modal_app()
except ValueError as e:assert 'frozen stage' in str(e)
else:raise AssertionError('remote registration silently defaulted to A')
"""
    subprocess.run([str(sdk), "-c", code], check=True, capture_output=True, text=True, timeout=30)


def test_registered_stage_mismatch_refused_before_runtime(monkeypatch):
    module = launcher()
    source = checked(module)
    monkeypatch.setattr(module, "REGISTERED_STAGE", "B")
    monkeypatch.setattr(module, "runtime_module", lambda: pytest.fail("runtime after stage drift"))
    with pytest.raises(ValueError, match="submitted source"):
        module.validate_submission(source, b"CPU inputs")


def test_execute_validation_handoff_uses_one_runtime_instance(monkeypatch, tmp_path):
    module = launcher()
    module.OUTPUT_ROOT = tmp_path
    source = {
        **checked(module),
        "run_id": "20261005-000000-0123456789ab",
        "monitoring_required": True,
    }
    monkeypatch.setattr(module, "source_manifest", lambda *a: {})
    token = object()
    calls = []
    frozen = {k: source[k] for k in ("plan", "panel", "files", "stage", "inputs_sha256")}

    def preflight(inputs, **kw):
        calls.append("preflight")
        assert inputs == b"CPU inputs"
        return frozen

    bound_deadline = []

    def issue(s, inputs, checked_result, **kw):
        calls.append("issue")
        assert s is source and checked_result is frozen
        bound_deadline.append(kw["deadline"])
        return token

    def run(s, inputs, storage, **kw):
        calls.append("run")
        assert kw["validated_submission"] is token
        assert kw["deadline"] == bound_deadline[0]
        return {
            "status": "graph_collection_complete",
            **{k: True for k in module.GATE_FLAGS},
            "gate_pass": True,
        }

    runtime = SimpleNamespace(preflight=preflight, issue_validation=issue, run=run)

    def load():
        calls.append("load")
        return runtime

    monkeypatch.setattr(module, "runtime_module", load)
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: calls.append("commit")))
    module.execute(source, b"CPU inputs", True)
    assert calls == ["load", "preflight", "issue", "run", "commit"]


def test_protocol_drift_cannot_issue_validation_capability(monkeypatch):
    module = launcher()
    source = {
        **checked(module),
        "run_id": "20261005-000000-0123456789ab",
        "monitoring_required": True,
    }
    monkeypatch.setattr(module, "source_manifest", lambda *a: {})
    runtime = SimpleNamespace(
        preflight=lambda *a, **kw: {"plan": {}, "panel": [], "files": {}},
        issue_validation=lambda *a, **kw: pytest.fail("issued after drift"),
    )
    with pytest.raises(ValueError, match="runtime protocol"):
        module.validate_submission(source, b"CPU inputs", runtime=runtime)
