"""CPU launcher/relocated-reference controls; no hydration or allocation."""

import importlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def m():
    spec = importlib.util.spec_from_file_location(
        "confirmation_launcher_cpu", "scripts/modal_dflash_confirmation.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def prepared(m, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    monkeypatch.syspath_prepend(str(Path("tests").resolve()))
    fixtures = importlib.import_module("test_dflash_confirmation_driver")
    driver = importlib.import_module("dflash_confirmation_driver")
    archive, audit, frozen = fixtures.frozen_fixture(driver, tmp_path)
    inputs = tmp_path / "inputs.json"
    inputs.write_bytes(driver.batch.canonical(frozen))
    checked = m.preflight(str(inputs), str(archive), str(audit))
    return archive, audit, frozen, inputs, checked


def test_cpu_preflight_complete_source30panel_and_readonly_reference(m, prepared):
    archive, audit, frozen, inputs, checked = prepared
    assert checked["status"] == "cpu_preflight_no_spend" and checked["compute_started"] is False
    assert set(checked["staged_files"]) == set(checked["source_pins"]) | {m.LAUNCHER}
    assert "src/specdec_robustness/attacks/literature_objectives.py" in checked["staged_files"]
    assert len(checked["panel"]) == 30 and sum(not r["warmup"] for r in checked["panel"]) == 24
    assert checked["resources"]["work_seconds"] == 750
    assert checked["resources"]["platform_seconds"] == 900
    assert checked["resources"]["output_volume"] != checked["resources"]["reference_volume"]
    assert len(checked["reference"]["metadata_files"]) == 3


def test_isolated_stage_has_no_live_dependency_imports(m, prepared, tmp_path):
    archive, audit, frozen, inputs, checked = prepared
    stage = tmp_path / "stage"
    for name in checked["staged_files"]:
        path = stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(m.LOCAL_ROOT / name, path)
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            str(stage / m.LAUNCHER),
            "--inputs-file",
            str(inputs),
            "--development-archive",
            str(archive),
            "--independent-audit",
            str(audit),
        ],
        cwd=stage,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    result = json.loads(completed.stdout)
    assert result["staged_files"] == checked["staged_files"]
    assert result["reference"] == checked["reference"]


def test_default_sdk_definition_declares_no_resources(m, monkeypatch):
    class App:
        def __init__(self, *args):
            pass

        def local_entrypoint(self):
            return lambda function: function

    monkeypatch.setitem(
        sys.modules, "modal", SimpleNamespace(__version__="1.5.1", App=App, is_local=lambda: True)
    )
    monkeypatch.setattr(sys, "argv", ["modal"])
    m.define_modal_app()
    assert m.worker is None and m.volume is None


def fake_sdk(monkeypatch, local):
    records = {"volumes": [], "definition": None, "image_env": {}}

    class Volume:
        def __init__(self, name):
            self.name = name
            self.readonly = False

        @classmethod
        def from_name(cls, name, **kwargs):
            v = cls(name)
            records["volumes"].append((v, kwargs))
            return v

        def read_only(self):
            self.readonly = True
            return self

    class Image:
        @classmethod
        def from_registry(cls, *args):
            return cls()

        def entrypoint(self, *args):
            return self

        def env(self, value):
            records["image_env"].update(value)
            return self

        def add_local_file(self, *args):
            return self

    class App:
        def __init__(self, *args):
            pass

        def function(self, **kwargs):
            records["definition"] = kwargs
            return lambda fn: fn

        def local_entrypoint(self):
            return lambda fn: fn

    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(
            __version__="1.5.1", App=App, Image=Image, Volume=Volume, is_local=lambda: local
        ),
    )
    return records


def test_remote_registration_uses_frozen_env_and_distinct_readonly_volume(m, monkeypatch, tmp_path):
    records = fake_sdk(monkeypatch, False)
    monkeypatch.setattr(sys, "argv", ["remote-import-no-client-options"])
    monkeypatch.setenv(m.REFERENCE_ENV, "20261005-064011-aaaaaaaaaaaa")
    monkeypatch.setattr(m, "METADATA_ROOT", tmp_path)
    monkeypatch.setenv(m.AUDIT_ENV, "audit.json")
    for name in ("audit.json", "audit.py", "download-manifest.json"):
        (tmp_path / name).write_text("{}")
    monkeypatch.setattr(m, "runtime_module", lambda root: SimpleNamespace())
    monkeypatch.setattr(m, "source_manifest", lambda *args: {})
    m.define_modal_app()
    d = records["definition"]
    assert d["gpu"] == "H100!" and d["cpu"] == 4 and d["memory"] == 65536
    assert d["timeout"] == 900 and d["retries"] == 0 and d["max_containers"] == 1
    assert d["volumes"]["/reference"].readonly and d["volumes"]["/history"].readonly
    assert not d["volumes"]["/data"].readonly
    assert len({v.name for v in d["volumes"].values()}) == 3
    assert records["image_env"][m.REFERENCE_ENV] == "20261005-064011-aaaaaaaaaaaa"
    assert records["image_env"]["HF_TOKEN_PATH"] == "/tmp/prototype-no-token"


def test_remote_missing_identity_denied_before_volume(m, monkeypatch):
    records = fake_sdk(monkeypatch, False)
    monkeypatch.delenv(m.REFERENCE_ENV, raising=False)
    with pytest.raises(ValueError, match="reference identity"):
        m.define_modal_app()
    assert records["volumes"] == []


def remote_context(m, prepared, tmp_path, monkeypatch):
    archive, audit, frozen, inputs, checked = prepared
    prefix = tmp_path / "reference" / "dflash-bracketed-results"
    remote = prefix / checked["reference"]["run_id"]
    shutil.copytree(archive, remote, ignore=shutil.ignore_patterns("download-manifest.json"))
    metadata = tmp_path / "reference-metadata"
    metadata.mkdir()
    for name, path in m.reference_metadata(audit, archive).items():
        shutil.copyfile(path, metadata / name)
    monkeypatch.setattr(m, "REFERENCE_PREFIX", prefix)
    monkeypatch.setattr(m, "METADATA_ROOT", metadata)
    monkeypatch.setattr(m, "ROOT", m.LOCAL_ROOT)
    runtime = m.runtime_module(m.LOCAL_ROOT)
    monkeypatch.setattr(runtime.driver, "READONLY_REFERENCE_PREFIX", prefix)
    monkeypatch.setenv(m.REFERENCE_ENV, checked["reference"]["run_id"])
    monkeypatch.setenv(m.AUDIT_ENV, checked["reference"]["audit_name"])
    source = dict(checked, run_id="20261005-080000-bbbbbbbbbbbb", monitoring_required=True)
    source["reference"] = dict(source["reference"], remote_archive_path=str(remote))
    return source, runtime, inputs.read_bytes(), remote


def test_remote_validation_full_bound_reference_before_runtime(m, prepared, tmp_path, monkeypatch):
    source, runtime, data, remote = remote_context(m, prepared, tmp_path, monkeypatch)
    m.validate_submission(source, data, runtime, time.monotonic() + 30)
    (remote / "status.json").write_text("{}")
    with pytest.raises(ValueError, match="hash/size"):
        m.validate_submission(source, data, runtime, time.monotonic() + 30)


def test_existing_output_not_touched(m, monkeypatch, tmp_path):
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path)
    m.volume = SimpleNamespace(commit=lambda: pytest.fail("commit"))
    rid = "20261005-080000-bbbbbbbbbbbb"
    target = tmp_path / rid
    target.mkdir()
    (target / "existing").write_text("unchanged")
    with pytest.raises(ValueError, match="existing run"):
        m.execute(dict(run_id=rid), b"", True)
    assert (target / "existing").read_text() == "unchanged"


def test_native_primary_kept_and_all_cleanup_actions_attempted(m, prepared, tmp_path, monkeypatch):
    source, runtime, data, remote = remote_context(m, prepared, tmp_path, monkeypatch)
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path / "results")
    monkeypatch.setattr(m, "runtime_module", lambda root: runtime)
    error = RuntimeError("native actual fixture")

    def run(*args, **kwargs):
        raise error

    monkeypatch.setattr(runtime, "run", run)
    commits = []

    def commit():
        commits.append(True)
        raise OSError("commit failure")

    m.volume = SimpleNamespace(commit=commit)
    with pytest.raises(RuntimeError) as caught:
        m.execute(source, data, True)
    assert caught.value is error and commits == [True]
    destination = m.OUTPUT_ROOT / source["run_id"]
    assert json.loads((destination / "launcher-status.json").read_text())["status"] == "failed"
    assert (destination / "submission/reference-metadata/download-manifest.json").exists()


def test_single_spawn_recording_failure_preserves_call_id(m, prepared, tmp_path, monkeypatch):
    archive, audit, frozen, inputs, checked = prepared
    monkeypatch.setattr(m, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(m, "preflight", lambda *args: checked)
    monkeypatch.setattr(m, "guard_pointer", lambda: None)
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach"])
    monkeypatch.setattr(
        m.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="commit\n")
    )
    calls = []

    def spawn(*args):
        calls.append(args)
        return SimpleNamespace(object_id="fc-existing-call")

    m.app = SimpleNamespace(app_id="ap-existing")
    m.worker = SimpleNamespace(spawn=spawn)
    original = m.write

    def write(path, value, **kwargs):
        if path.name == "prototype-live-run.json":
            raise OSError("pointer disk failure")
        original(path, value, **kwargs)

    monkeypatch.setattr(m, "write", write)
    with pytest.raises(OSError, match="pointer disk"):
        m.modal_main(True, str(inputs), str(archive), str(audit))
    assert len(calls) == 1
    receipt = next((tmp_path / "runs").glob("modal-dflash-confirmation-launch-*.json"))
    assert json.loads(receipt.read_text())["call_id"] == "fc-existing-call"
    assert (tmp_path / "runs/dflash-confirmation-submit.lock").exists()
    with pytest.raises(FileExistsError):
        m.modal_main(True, str(inputs), str(archive), str(audit))
    assert len(calls) == 1


def test_execute_real_driver_and_native_map_with_injected_server(
    m, prepared, tmp_path, monkeypatch
):
    """Actual three-layer orchestration; every model/process/device operation is stubbed."""
    from contextlib import contextmanager

    source, runtime, data, remote = remote_context(m, prepared, tmp_path, monkeypatch)
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path / "results")
    monkeypatch.setattr(m, "runtime_module", lambda root: runtime)
    document = runtime.driver.preflight(data)
    dev = runtime.development
    references = {
        t.task_id: t.prompt.reference
        for t in {
            **runtime.driver.batch.tasks(document["proposal"]),
            **runtime.driver.confirmation_tasks(document["proposal"]),
        }.values()
    }
    tasks = {r["id"]: r for r in document["manifest"]}
    by_id = {500 + i: reference for i, reference in enumerate(set(references.values()))}
    code = {text: token for token, text in by_id.items()}
    lookup = {c["rendered_text"]: c["input_ids"] for c in document["rendered_cases"]}
    renderer = SimpleNamespace(
        counter=lambda s: len(s),
        verify=lambda cases: None,
        receipt=dict(
            asset_sha256=document["proposal"]["tokenizer"]["asset_sha256"],
            template_kwargs=runtime.TEMPLATE_KWARGS,
        ),
    )
    monkeypatch.setattr(runtime, "Renderer", lambda *args: renderer)

    def prepare(self, deadline):
        self.package = tmp_path / "fake-package"
        self.before = {"native": "same"}
        self.tokenizer = SimpleNamespace(
            encode=lambda text, **kwargs: SimpleNamespace(ids=lookup[text]),
            decode=lambda ids, **kwargs: by_id[ids[0]],
        )
        self.prepared = True

    monkeypatch.setattr(dev.NativeLifecycle, "prepare", prepare)
    phase_starts = []

    def start(self, role, phase, deadline, output):
        self.prepare(deadline)
        phase_starts.append((role, phase))
        self.server = SimpleNamespace(pid=123, wait=lambda **kwargs: 0)
        self.session = dev.NativeSession(self, phase, output)
        return self.session

    monkeypatch.setattr(dev.NativeLifecycle, "start", start)
    monkeypatch.setattr(dev.prototype.old, "audit_native_sources", lambda *args: {"native": "same"})

    def kill(pid, sig):
        if sig == 0:
            raise ProcessLookupError

    monkeypatch.setattr(dev.os, "killpg", kill)
    idle = []
    monkeypatch.setattr(
        dev.measurement, "require_idle_gpu", lambda deadline, path: idle.append(str(path))
    )
    gc = []
    monkeypatch.setattr(
        dev.measurement,
        "confirm_startup_gc",
        lambda **kwargs: gc.append(kwargs) or dict(gc_endpoint_accepted=True),
    )

    @contextmanager
    def response(payload, deadline):
        rid = payload["rid"]
        row = tasks[rid]
        text = references[row["task_id"]]
        meta = dict(
            id=rid,
            prompt_tokens=len(payload["input_ids"]),
            completion_tokens=2,
            finish_reason=dict(type="stop", matched=248046),
        )
        if row["phase"] == "speculative":
            meta.update(spec_verify_ct=1, spec_num_correct_drafts=1, spec_num_proposed_drafts=7)
        body = runtime.batch.canonical(
            dict(
                text=text,
                output_ids=[code[text], 248046],
                prompt_token_ids=payload["input_ids"],
                meta_info=meta,
            )
        )
        yield SimpleNamespace(status=200, body=body)

    monkeypatch.setattr(dev, "open_response", response)
    monkeypatch.setattr(
        dev, "read_body", lambda response, deadline, chunks: chunks.append(response.body)
    )
    commits = []
    m.volume = SimpleNamespace(commit=lambda: commits.append(True))
    result = m.execute(source, data, True)
    assert result["status"] == "confirmation_collection_complete" and commits == [True]
    destination = m.OUTPUT_ROOT / source["run_id"]
    summary = json.loads((destination / "confirmation/summary.json").read_text())
    assert len(summary["rows"]) == 30 and summary["arm_query_charges"] == dict(
        method=12, control=12
    )
    assert summary["greedy_identity_met"] is True and summary["native_counter_coverage_met"] is True
    assert phase_starts == [
        ("target", "target_before"),
        ("speculative", "speculative"),
        ("target", "target_after"),
    ]
    assert len(gc) == 3 and len(idle) >= 6
    assert not (destination / "launcher-failure.json").exists()


def test_receipt_and_exclusive_lease_exist_before_spawn(m, prepared, tmp_path, monkeypatch):
    archive, audit, frozen, inputs, checked = prepared
    monkeypatch.setattr(m, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(m, "preflight", lambda *args: checked)
    monkeypatch.setattr(m, "guard_pointer", lambda: None)
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach"])
    monkeypatch.setattr(
        m.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="commit\n")
    )
    calls = []

    def spawn(source, data, approved):
        paths = list((tmp_path / "runs").glob("modal-dflash-confirmation-launch-*.json"))
        assert len(paths) == 1 and json.loads(paths[0].read_text())["status"] == "submitting"
        assert (tmp_path / "runs/dflash-confirmation-submit.lock").exists()
        assert approved is True and m.digest(data) == source["inputs_sha256"]
        assert not (tmp_path / "runs/prototype-live-run.json").exists()
        calls.append(True)
        return SimpleNamespace(object_id="fc-frozen")

    m.app = SimpleNamespace(app_id="ap-frozen")
    m.worker = SimpleNamespace(spawn=spawn)
    m.modal_main(True, str(inputs), str(archive), str(audit))
    assert calls == [True]
    pointer = json.loads((tmp_path / "runs/prototype-live-run.json").read_text())
    assert pointer["call_id"] == "fc-frozen" and pointer["run_kind"] == m.RUN_KIND


def test_uncertain_spawn_is_never_retried(m, prepared, tmp_path, monkeypatch):
    archive, audit, frozen, inputs, checked = prepared
    monkeypatch.setattr(m, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(m, "preflight", lambda *args: checked)
    monkeypatch.setattr(m, "guard_pointer", lambda: None)
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach"])
    monkeypatch.setattr(
        m.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="commit\n")
    )
    error = ConnectionError("spawn may have reached controller")
    calls = []

    def spawn(*args):
        calls.append(True)
        raise error

    m.app = SimpleNamespace(app_id="ap-existing")
    m.worker = SimpleNamespace(spawn=spawn)
    with pytest.raises(ConnectionError) as caught:
        m.modal_main(True, str(inputs), str(archive), str(audit))
    assert caught.value is error and calls == [True]
    receipt = json.loads(
        next((tmp_path / "runs").glob("modal-dflash-confirmation-launch-*.json")).read_text()
    )
    assert receipt["status"] == "submission_ambiguous" and receipt["app_id"] == "ap-existing"
    with pytest.raises(FileExistsError):
        m.modal_main(True, str(inputs), str(archive), str(audit))
    assert calls == [True]


def test_late_cleanup_prevents_success_and_commits_failure_override(
    m, prepared, tmp_path, monkeypatch
):
    source, runtime, data, remote = remote_context(m, prepared, tmp_path, monkeypatch)
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path / "results")
    monkeypatch.setattr(m, "runtime_module", lambda root: runtime)
    expired = [False]
    original_remaining = runtime.development.remaining

    def remaining(deadline):
        if expired[0]:
            raise TimeoutError("late commit deadline")
        original_remaining(deadline)

    monkeypatch.setattr(runtime.development, "remaining", remaining)

    def run(*args, **kwargs):
        root = kwargs["output"]
        (root / "confirmation").mkdir(parents=True)
        (root / "confirmation/terminal-status.json").write_text(
            '{"status":"confirmation_collection_complete"}'
        )
        (root / "status.json").write_text('{"status":"confirmation_collection_complete"}')
        return dict(status="confirmation_collection_complete")

    monkeypatch.setattr(runtime, "run", run)
    commits = []

    def commit():
        commits.append(True)
        expired[0] = True

    m.volume = SimpleNamespace(commit=commit)
    with pytest.raises(TimeoutError, match="late commit"):
        m.execute(source, data, True)
    root = m.OUTPUT_ROOT / source["run_id"]
    assert json.loads((root / "launcher-failure.json").read_text())["status"] == "failed"
    assert commits == [True, True]


def test_stale_submitted_pointer_blocks_new_call(m, tmp_path, monkeypatch):
    monkeypatch.setattr(m, "LOCAL_ROOT", tmp_path)
    m.write(
        tmp_path / "runs/prototype-live-run.json", dict(status="submitted", call_id="fc-unknown")
    )
    with pytest.raises(ValueError, match="occupied"):
        m.guard_pointer()
    assert (
        json.loads((tmp_path / "runs/prototype-live-run.json").read_text())["call_id"]
        == "fc-unknown"
    )


def test_local_preflight_relative_audit_uses_explicit_original_base(
    m, prepared, tmp_path, monkeypatch
):
    archive, audit, frozen, inputs, checked = prepared
    runtime = m.runtime_module(m.LOCAL_ROOT)
    document = runtime.driver.strict(audit.read_bytes())
    document["archive"] = archive.name
    audit.write_bytes(runtime.driver.batch.canonical(document))
    frozen["development_receipt"]["independent_audit_sha256"] = m.digest(audit.read_bytes())
    inputs.write_bytes(runtime.driver.batch.canonical(frozen))
    stage = tmp_path / "frozen-cwd"
    stage.mkdir()
    monkeypatch.setattr(m, "ORIGINAL_ARCHIVE_BASE", archive.parent)
    monkeypatch.chdir(stage)
    result = m.preflight(str(inputs), str(archive), str(audit))
    assert result["reference"]["original_archive_base"] == str(archive.parent)
    assert result["reference"]["original_archive_path"] == archive.name
    monkeypatch.setattr(m, "ORIGINAL_ARCHIVE_BASE", stage)
    with pytest.raises(ValueError, match="audit archive binding"):
        m.preflight(str(inputs), str(archive), str(audit))
