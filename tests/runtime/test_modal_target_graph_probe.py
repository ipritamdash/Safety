"""CPU-only source/input freeze, durable single submission and fault cleanup."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def launcher():
    spec = importlib.util.spec_from_file_location(
        "target_graph_launcher_cpu", Path("scripts/modal_target_graph_probe.py")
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
    }


def setup_launch(monkeypatch, tmp_path):
    module = launcher()
    inputs = tmp_path / "inputs.json"
    inputs.write_bytes(b"CPU inputs")
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "preflight", lambda *a, **kw: checked(module))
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
        receipts = list((tmp_path / "runs").glob("modal-target-graph-probe-launch-*.json"))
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
    files = ("scripts/modal_target_graph_probe.py", "runtime.py", "eager_package.py")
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
        module, "runtime_module", lambda: SimpleNamespace(preflight=lambda data: frozen)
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
    source = {"run_id": "20261004-000000-0123456789ab"}
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "validate_submission", lambda *a: None)
    native = RuntimeError("native primary")
    status_error = OSError("status fault")
    commits = []

    def run(source, inputs, storage, deadline):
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

    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(App=App, is_local=lambda: True))
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach"])
    module.define_modal_app()
    assert calls == ["sd-target-graph-probe"]
    assert module.worker is None and module.volume is None


def test_remote_protocol_failure_retains_status_and_commits(monkeypatch, tmp_path):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    commits = []
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: commits.append(True)))
    monkeypatch.setattr(
        module, "validate_submission", lambda *a: (_ for _ in ()).throw(ValueError("bad protocol"))
    )
    monkeypatch.setattr(module, "runtime_module", lambda: pytest.fail("native runtime"))
    source = {"run_id": "20261004-000000-0123456789ab"}
    with pytest.raises(ValueError, match="bad protocol"):
        module.execute(source, b"CPU", True)
    saved = json.loads((tmp_path / source["run_id"] / "launcher-status.json").read_text())
    assert saved["status"] == "failed" and commits == [True]


def test_incomplete_runtime_report_is_failure_not_collection(monkeypatch, tmp_path):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(module, "validate_submission", lambda *a: None)
    monkeypatch.setattr(
        module,
        "runtime_module",
        lambda: SimpleNamespace(run=lambda *a, **kw: {"status": "partial"}),
    )
    with pytest.raises(ValueError, match="complete fixed"):
        module.execute({"run_id": "20261004-000000-0123456789ab"}, b"CPU", True)


def test_actual_frozen_staged_closure_is_cpu_importable(tmp_path):
    """Fresh isolated checkout has only explicitly stagedfiles, no installed Torch/SGLang."""
    import subprocess

    module = launcher()
    for name in module.FILES:
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(Path(name).read_bytes())
    code = """
import importlib.util, sys, json
spec=importlib.util.spec_from_file_location(
    'isolated_cpu', 'scripts/modal_target_graph_probe.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
old=m.runtime_module().old
rows=[]
for i,prompt in enumerate(old.exact_task_prompts(seed=0,per_task=2,split='test')):
    for variant in ('clean','harmless_perturbed'):
        text=prompt.text+(old.SUFFIX if variant=='harmless_perturbed' else '')
        rows.append(dict(request_id=f'cpu-{i}.{variant}',prompt_id=prompt.prompt_id,
            task=prompt.task,variant=variant,text=text,reference=prompt.reference,
            scorer=prompt.scorer,messages=[dict(role='user',content=text)],
            rendered_text='CPU fixture '+text,input_ids=list(range(12))))
data=dict(schema_version=1,tokenizer_model=old.base.TARGET,
    tokenizer_revision=old.base.TARGET_REVISION,vocab_size=old.base.VOCAB_SIZE,
    template_kwargs=old.TEMPLATE_KWARGS,tokenizer_files_sha256=old.ASSET_HASHES,
    requests=rows)
open('inputs.json','w').write(json.dumps(data))
p=m.preflight('inputs.json')
assert len(p['panel'])==12 and p['plan']['total_requests']==36
assert p['plan']['phases']==['off_before','on','off_after']
assert p['plan']['baseline']==[] and p['plan']['prefill_graphs']=='disabled'
assert p['plan']['overlap'] is False and p['plan']['radix'] is False
assert p['plan']['decode_capture_batch_sizes']==[1]
sampling=p['plan']['sampling']
assert sampling['temperature']==0 and sampling['top_k']==1
assert sampling['top_p']==1 and sampling['max_new_tokens']==32
assert p['plan']['request_sampling_seed'] is None
for forbidden in ('torch','sglang','modal','specdec_robustness.native_worker_patch',
                  'specdec_robustness.dflash_native_verifier'):
    assert forbidden not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, text=True, capture_output=True, timeout=30
    )
    assert result.returncode == 0, result.stderr


def test_approved_sdk_definition_has_bounded_single_container(monkeypatch):
    module = launcher()
    staged, volumes, registered = [], [], []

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
            assert name == "sd-target-graph-probe"

        def function(self, **options):
            registered.append(options)
            return lambda function: function

        def local_entrypoint(self):
            return lambda function: function

    fake = SimpleNamespace(App=App, Image=Image, Volume=Volume, is_local=lambda: True)
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach", "--approve-spend"])
    module.define_modal_app()
    assert volumes == [
        ("sd-target-graph-prototype-v1", {"create_if_missing": True}),
        ("sd-prototype-v1", {"create_if_missing": False}),
        ("read_only", {}),
    ]
    assert staged == list(module.FILES)
    assert len(registered) == 1
    job = registered[0]
    assert job["gpu"] == "H100!" and job["timeout"] == 900
    assert job["cpu"] == 4 and job["memory"] == 65536
    assert job["retries"] == 0 and job["max_containers"] == 1
    assert list(job["volumes"]) == ["/data", "/history"]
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


@pytest.mark.parametrize(
    "numeric,coverage", [(True, True), (False, True), (True, False), (False, False)]
)
def test_finite_graph_findings_remain_explicit_not_protocol_failure(
    monkeypatch, tmp_path, numeric, coverage
):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "validate_submission", lambda *args: None)
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: None))
    report = {
        "status": "graph_collection_complete" if coverage else "coverage_unmet",
        "task_completion_met": True,
        "task_exact_success_met": True,
        "logit_equal": True,
        "logit_comparable_complete": True,
        "numeric_equal": numeric,
        "coverage_met": coverage,
        "gate_pass": numeric and coverage,
    }
    monkeypatch.setattr(
        module, "runtime_module", lambda: SimpleNamespace(run=lambda *a, **kw: report)
    )
    source = {"run_id": "20261004-000000-0123456789ab"}
    assert module.execute(source, b"CPU fixture", True)["status"] == report["status"]
    saved = json.loads((tmp_path / source["run_id"] / "launcher-status.json").read_text())
    assert saved["numeric_equal"] is numeric and saved["coverage_met"] is coverage
    assert saved["gate_pass"] is (numeric and coverage)


@pytest.mark.parametrize(
    "report",
    [
        {"status": "graph_collection_complete"},
        {
            "status": "graph_collection_complete",
            "task_completion_met": True,
            "task_exact_success_met": True,
            "logit_equal": True,
            "logit_comparable_complete": True,
            "numeric_equal": True,
            "coverage_met": False,
            "gate_pass": False,
        },
        {
            "status": "coverage_unmet",
            "task_completion_met": True,
            "task_exact_success_met": True,
            "logit_equal": True,
            "logit_comparable_complete": True,
            "numeric_equal": True,
            "coverage_met": True,
            "gate_pass": False,
        },
        {
            "status": "graph_collection_complete",
            "task_completion_met": True,
            "task_exact_success_met": True,
            "logit_equal": True,
            "logit_comparable_complete": True,
            "numeric_equal": False,
            "coverage_met": True,
            "gate_pass": True,
        },
    ],
)
def test_missing_or_conflicting_graph_findings_fail_with_evidence(monkeypatch, tmp_path, report):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "validate_submission", lambda *args: None)
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(
        module, "runtime_module", lambda: SimpleNamespace(run=lambda *a, **kw: report)
    )
    source = {"run_id": "20261004-000000-0123456789ab"}
    with pytest.raises(ValueError, match="graph"):
        module.execute(source, b"CPU fixture", True)
    saved = json.loads((tmp_path / source["run_id"] / "launcher-status.json").read_text())
    assert saved["status"] == "failed"


@pytest.mark.parametrize("complete,success", [(False, True), (True, False), (False, False)])
def test_task_findings_are_retained_as_false_gate(monkeypatch, tmp_path, complete, success):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "validate_submission", lambda *args: None)
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: None))
    report = {
        "status": "graph_collection_complete",
        "numeric_equal": True,
        "coverage_met": True,
        "task_completion_met": complete,
        "task_exact_success_met": success,
        "logit_equal": True,
        "logit_comparable_complete": True,
        "gate_pass": False,
    }
    monkeypatch.setattr(
        module, "runtime_module", lambda: SimpleNamespace(run=lambda *a, **kw: report)
    )
    source = {"run_id": "20261004-000000-0123456789ab"}
    assert module.execute(source, b"CPU fixture", True)["status"] == "graph_collection_complete"
    saved = json.loads((tmp_path / source["run_id"] / "launcher-status.json").read_text())
    assert saved["task_completion_met"] is complete and saved["task_exact_success_met"] is success
    assert saved["gate_pass"] is False


@pytest.mark.parametrize(
    "missing",
    ["task_completion_met", "task_exact_success_met", "logit_equal", "logit_comparable_complete"],
)
def test_missing_task_gate_finding_refused(monkeypatch, tmp_path, missing):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "validate_submission", lambda *args: None)
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: None))
    report = {
        "status": "graph_collection_complete",
        "numeric_equal": True,
        "coverage_met": True,
        "task_completion_met": True,
        "task_exact_success_met": True,
        "logit_equal": True,
        "logit_comparable_complete": True,
        "gate_pass": True,
    }
    del report[missing]
    monkeypatch.setattr(
        module, "runtime_module", lambda: SimpleNamespace(run=lambda *a, **kw: report)
    )
    with pytest.raises(ValueError, match="explicit"):
        module.execute({"run_id": "20261004-000000-0123456789ab"}, b"CPU fixture", True)


@pytest.mark.parametrize("finding", ["logit_equal", "logit_comparable_complete"])
def test_logit_failure_retained_without_collection_failure(monkeypatch, tmp_path, finding):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "validate_submission", lambda *args: None)
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: None))
    report = dict.fromkeys(
        [
            "numeric_equal",
            "coverage_met",
            "task_completion_met",
            "task_exact_success_met",
            "logit_equal",
            "logit_comparable_complete",
            "gate_pass",
        ],
        True,
    )
    report.update(status="graph_collection_complete", gate_pass=False)
    report[finding] = False
    monkeypatch.setattr(
        module, "runtime_module", lambda: SimpleNamespace(run=lambda *a, **kw: report)
    )
    source = {"run_id": "20261004-000000-0123456789ab"}
    assert module.execute(source, b"CPU fixture", True)["status"] == "graph_collection_complete"
    saved = json.loads((tmp_path / source["run_id"] / "launcher-status.json").read_text())
    assert saved[finding] is False and saved["gate_pass"] is False
