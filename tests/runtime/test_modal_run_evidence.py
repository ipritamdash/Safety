"""Read-only evidence protocol tests with fake existing calls and volume streams."""

import asyncio
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def module():
    name = "modal_run_evidence_cpu_test"
    spec = importlib.util.spec_from_file_location(name, Path("scripts/modal_run_evidence.py"))
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def pointer(tmp_path, *, monitoring=True, kind="original_verifier_model_diagnostic"):
    record = {
        "run_id": "cpu-run-0123",
        "run_kind": kind,
        "call_id": "fc-CPU123",
        "volume": "existing-evidence",
        "remote_run_dir": "/results/cpu-run-0123",
        "monitoring_required": monitoring,
        "profile": "recorded-profile",
        "untrusted_extra": "SECRET_GENERATION_DO_NOT_PRINT",
    }
    path = tmp_path / "pointer.json"
    path.write_text(json.dumps(record))
    return path, record


class Pending(Exception):
    pass


class ExistingVolume:
    def __init__(self, record, *, state="diagnostic_collection_complete"):
        self.root = record["remote_run_dir"]
        self.data = {
            self.root + "/status.json": json.dumps({"status": state}).encode(),
            self.root + "/evidence/summary.json": b'{"raw": "RAW_GENERATION"}',
            self.root + "/evidence/arrays.bin": b"\x00\xff\x12\x34",
        }
        if record["run_kind"] in {
            "original_task_prototype",
            "target_graph_diagnostic",
            "original_graph_diagnostic",
            "structured_prompt_measurement_diagnostic",
        }:
            self.data.pop(self.root + "/evidence/summary.json")
            self.data[self.root + "/summary.json"] = b'{"raw": "RAW_GENERATION"}'
            self.data[self.root + "/launcher-status.json"] = json.dumps(
                {
                    "status": "measurement_collection_complete"
                    if record["run_kind"] == "structured_prompt_measurement_diagnostic"
                    else "graph_collection_complete"
                    if record["run_kind"]
                    in {"target_graph_diagnostic", "original_graph_diagnostic"}
                    else "task_collection_complete"
                }
            ).encode()
        self.reads = []
        self.listings = 0
        self.chunks = {}
        self.failures = {}
        self.before_read = None
        self.entries_override = None
        self.delay = 0
        self.read_file = SimpleNamespace(aio=self.read)
        self.iterdir = SimpleNamespace(aio=self.entries)

    async def read(self, path):
        self.reads.append(path)
        if self.before_read is not None:
            self.before_read(path, self.reads.count(path))
        if self.delay:
            await asyncio.sleep(self.delay)
        if path in self.failures:
            yield self.data.get(path, b"")[:1]
            raise self.failures[path]
        if path not in self.data:
            raise FileNotFoundError("SECRET_REMOTE_ERROR")
        for part in self.chunks.get(path, [self.data[path]]):
            yield part

    async def entries(self, path, *, recursive):
        assert path == self.root and recursive is True
        self.listings += 1
        if self.entries_override is not None:
            entries = self.entries_override(self.listings)
        else:
            entries = [entry(key, len(data)) for key, data in self.data.items()]
        for item in entries:
            yield item


def entry(path, size=0, kind="FILE", mtime=123):
    return SimpleNamespace(path=path, size=size, type=SimpleNamespace(name=kind), mtime=mtime)


def sdk_for(record, volume, *, pending=False, call_error=None):
    calls = []

    def from_name(name, *, create_if_missing):
        assert name == record["volume"] and create_if_missing is False
        calls.append(("existing_volume", name))
        return volume

    async def get(*, timeout):
        assert timeout == 0
        calls.append(("get", timeout))
        if pending:
            raise TimeoutError()
        if call_error is not None:
            raise call_error
        return {"raw": "RAW_GENERATION"}

    async def get_call_graph():
        calls.append(("get_call_graph",))
        return [
            SimpleNamespace(
                function_call_id=record["call_id"],
                input_id="in-Test",
                children=[],
                status=SimpleNamespace(name="PENDING" if pending else "FAILURE"),
            )
        ]

    def from_id(call_id):
        assert call_id == record["call_id"]
        calls.append(("existing_call", call_id))
        return SimpleNamespace(
            get=SimpleNamespace(aio=get), get_call_graph=SimpleNamespace(aio=get_call_graph)
        )

    sdk = SimpleNamespace(
        Volume=SimpleNamespace(from_name=from_name),
        FunctionCall=SimpleNamespace(from_id=from_id),
        exception=SimpleNamespace(TimeoutError=Pending),
        calls=calls,
    )
    return sdk


def markers(root):
    return list(root.rglob("download-manifest.json")) if root.exists() else []


def partials(root):
    if not root.exists():
        return []
    return [
        p for p in root.glob("*/*") if p.is_dir() and not p.name.endswith("-resume-checkpoints")
    ]


def test_default_preflight_is_local_no_sdk_or_output(module, monkeypatch, tmp_path, capsys):
    path, _ = pointer(tmp_path)
    monkeypatch.setattr(module, "load_sdk", lambda _: pytest.fail("SDK hydrated"))
    assert module.main(["--pointer", str(path), "--output-root", str(tmp_path / "outputs")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["sdk_imported"] is False and result["remote_operations"] == 0
    assert result["status"] == "local_preflight_complete"
    assert "untrusted_extra" not in result["recorded_run"]
    assert not (tmp_path / "outputs").exists()


def test_fresh_process_default_import_blocks_all_modal_imports(tmp_path):
    path, _ = pointer(tmp_path)
    program = (
        "import importlib.abc,runpy,sys; "
        "exec('class NoSDK(importlib.abc.MetaPathFinder):\\n"
        " def find_spec(self,name,*args):\\n"
        '  if name == \\"modal\\" or name.startswith(\\"modal.\\"): '
        'raise AssertionError(\\"SDK import\\")\'); '
        "sys.meta_path.insert(0,NoSDK()); "
        "sys.argv=['scripts/modal_run_evidence.py','--pointer',sys.argv[1]]; "
        "runpy.run_path('scripts/modal_run_evidence.py',run_name='__main__')"
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(path)], capture_output=True, text=True, timeout=5
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["sdk_imported"] is False


def test_monitor_false_observe_is_noop_even_without_sdk(module, monkeypatch, tmp_path):
    path, _ = pointer(tmp_path, monitoring=False)
    monkeypatch.setattr(module, "load_sdk", lambda _: pytest.fail("SDK hydrated"))
    assert module.observe(path, tmp_path / "out") == {
        "status": "monitoring_not_required",
        "remote_operations": 0,
    }
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "kind",
    [
        "original_verifier_model_diagnostic",
        "original_task_prototype",
        "target_graph_diagnostic",
        "original_graph_diagnostic",
        "structured_prompt_measurement_diagnostic",
    ],
)
def test_observe_unique_existing_call_snapshot_and_layout(module, tmp_path, kind):
    path, record = pointer(tmp_path, kind=kind)
    volume = ExistingVolume(record)
    sdk = sdk_for(record, volume, pending=True)
    first = module.observe(path, tmp_path / "out", sdk=sdk)
    second = module.observe(path, tmp_path / "out", sdk=sdk)
    assert first["snapshot"] != second["snapshot"]
    saved = json.loads(Path(first["snapshot"]).read_bytes())
    assert saved["call"]["observation"] == "pending"
    assert saved["call"]["reason"] == "matching_call_graph_pending"
    assert saved["pointer_sha256"] == module.sha(path.read_bytes())
    expected = (
        "summary.json"
        if kind
        in {
            "original_task_prototype",
            "target_graph_diagnostic",
            "original_graph_diagnostic",
            "structured_prompt_measurement_diagnostic",
        }
        else "evidence/summary.json"
    )
    assert saved["files"][expected]["value"] == {"raw": "RAW_GENERATION"}
    if kind == "original_task_prototype":
        assert (
            saved["files"]["launcher-status.json"]["value"]["status"] == "task_collection_complete"
        )
    if kind in {"target_graph_diagnostic", "original_graph_diagnostic"}:
        assert (
            saved["files"]["launcher-status.json"]["value"]["status"] == "graph_collection_complete"
        )
    assert sdk.calls.count(("get", 0)) == 2


@pytest.mark.parametrize(
    "marker",
    [
        "launcher-failure.json",
        "confirmation-native-failure.json",
        "confirmation/terminal-failure.json",
    ],
)
def test_confirmation_failure_marker_overrides_completed_observation(module, tmp_path, marker):
    path, record = pointer(tmp_path, kind="dflash_confirmation_diagnostic")
    volume = ExistingVolume(record, state="confirmation_collection_complete")
    volume.data[volume.root + "/confirmation/summary.json"] = b'{"collection_complete":true}'
    volume.data[volume.root + "/launcher-status.json"] = (
        b'{"status":"confirmation_collection_complete"}'
    )
    volume.data[volume.root + "/" + marker] = b'{"status":"failed","reason":"late cleanup"}'
    result = module.observe(path, tmp_path / "out", sdk=sdk_for(record, volume, pending=True))
    assert result["remote_status"] == "failed"
    saved = json.loads(Path(result["snapshot"]).read_bytes())
    assert saved["files"][marker]["value"]["reason"] == "late cleanup"
    assert saved["files"]["status.json"]["value"]["status"] == "confirmation_collection_complete"


def test_observe_cli_never_prints_raw_result_or_exception(module, monkeypatch, tmp_path, capsys):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    sdk = sdk_for(record, volume)
    monkeypatch.setattr(module, "load_sdk", lambda _: sdk)
    assert (
        module.main(["--observe", "--pointer", str(path), "--output-root", str(tmp_path / "out")])
        == 0
    )
    output = capsys.readouterr().out
    assert "RAW_GENERATION" not in output and "SECRET" not in output
    snapshot = Path(json.loads(output)["snapshot"])
    assert json.loads(snapshot.read_bytes())["call"]["result"] == {"raw": "RAW_GENERATION"}
    sdk = sdk_for(record, volume, call_error=RuntimeError("SECRET_REMOTE_ERROR"))
    monkeypatch.setattr(module, "load_sdk", lambda _: sdk)
    assert (
        module.main(["--observe", "--pointer", str(path), "--output-root", str(tmp_path / "out")])
        == 0
    )
    output = capsys.readouterr().out
    assert "SECRET" not in output and json.loads(output)["call_observation"] == "error"


def test_terminal_timeout_subclass_is_error_not_pending(module, tmp_path):
    class Expired(Pending):
        pass

    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    result = module.observe(
        path, tmp_path / "out", sdk=sdk_for(record, volume, call_error=Expired("SECRET"))
    )
    saved = json.loads(Path(result["snapshot"]).read_bytes())
    assert result["call_observation"] == "error"
    assert saved["call"]["error"]["type"].endswith("Expired")
    assert "SECRET" not in Path(result["snapshot"]).read_text()


def test_actual_installed_sdk_pending_and_terminal_class_identities_no_remote():
    if importlib.util.find_spec("modal") is not None:
        interpreter = sys.executable
    else:
        executable = shutil.which("modal")
        if executable is None:
            pytest.skip("Modal CLI interpreter unavailable; fake SDK protocol tests still run")
        first_line = Path(executable).read_text().splitlines()[0]
        interpreter = first_line.removeprefix("#!")
        if (
            not first_line.startswith("#!/")
            or not Path(interpreter).is_file()
            or not Path(interpreter).name.startswith("python")
        ):
            pytest.skip("Modal CLI has no directly executable Python interpreter")
    program = r"""
import asyncio, importlib.util, json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from modal import exception
from modal._functions import _Invocation
from modal._serialization import serialize
from modal_proto import api_pb2
name = 'evidence_real_sdk_test'
spec = importlib.util.spec_from_file_location(name, 'scripts/modal_run_evidence.py')
module = importlib.util.module_from_spec(spec)
sys.modules[name] = module
spec.loader.exec_module(module)
async def check():
    observed = []
    cases = [
        ('pending', [], 1, TimeoutError, 'pending'),
        ('expired', [], 0, exception.OutputExpiredError, 'error'),
        ('function_timeout', [SimpleNamespace(result=api_pb2.GenericResult(
            status=api_pb2.GenericResult.GENERIC_STATUS_TIMEOUT, exception='SECRET'),
            data_format=0)], 0, exception.FunctionTimeoutError, 'error'),
        ('remote_builtin_timeout', [SimpleNamespace(result=api_pb2.GenericResult(
            status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
            data=serialize(TimeoutError('SECRET shared work deadline exhausted'))),
            data_format=api_pb2.DATA_FORMAT_PICKLE)], 0, TimeoutError, 'error'),
    ]
    with tempfile.TemporaryDirectory() as directory:
        for label, outputs, unfinished, expected_type, expected_observation in cases:
            async def pop(**kwargs):
                assert kwargs == dict(index=0, timeout=0, clear_on_success=False)
                return SimpleNamespace(outputs=outputs, num_unfinished_inputs=unfinished)
            invocation = SimpleNamespace(pop_function_call_outputs=pop, stub=None, client=None)
            async def get(*, timeout):
                assert timeout == 0
                return await _Invocation.poll_function(invocation, timeout=timeout)
            try:
                await get(timeout=0)
            except Exception as error:
                assert type(error) is expected_type, (label, type(error))
            else:
                raise AssertionError(label)
            async def read(path):
                yield b'{"status":"collecting"}'
            async def get_call_graph():
                return [SimpleNamespace(function_call_id='fc-Test', input_id='in-Test',
                    children=[], status=SimpleNamespace(
                        name='PENDING' if label == 'pending' else 'FAILURE'))]
            volume = SimpleNamespace(read_file=SimpleNamespace(aio=read))
            sdk = SimpleNamespace(
                Volume=SimpleNamespace(from_name=lambda *a, **k: volume),
                FunctionCall=SimpleNamespace(from_id=lambda *a: SimpleNamespace(
                    get=SimpleNamespace(aio=get),
                    get_call_graph=SimpleNamespace(aio=get_call_graph))), exception=exception)
            destination = Path(directory) / label
            destination.mkdir()
            result = await module.observe_async(dict(
                run_kind='original_verifier_model_diagnostic', volume='existing',
                call_id='fc-Test', remote_run_dir='/results/fixed',
                monitoring_required=True), 'fixed', destination, sdk, module.DEFAULT_LIMITS)
            assert result['call_observation'] == expected_observation
            saved = json.loads((destination / 'observation.json').read_bytes())
            assert 'SECRET' not in (destination / 'observation.json').read_text()
            observed.append(dict(case=label, actual_type=expected_type.__module__ + '.' +
                expected_type.__qualname__, observation=saved['call']['observation']))
    return observed
print(json.dumps(asyncio.run(check())))
"""
    result = subprocess.run(
        [interpreter, "-c", program], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
    actual = json.loads(result.stdout)
    assert actual[0] == {
        "case": "pending",
        "actual_type": "builtins.TimeoutError",
        "observation": "pending",
    }
    assert [row["observation"] for row in actual] == ["pending", "error", "error", "error"]
    assert actual[-1]["actual_type"] == "builtins.TimeoutError"


@pytest.mark.parametrize(
    "statuses,expected",
    [
        ([], "unknown"),
        (["SUCCESS"], "unknown"),
        (["PENDING"], "pending"),
        (["FAILURE"], "error"),
        (["TIMEOUT"], "error"),
        (["TERMINATED"], "error"),
        (["INIT_FAILURE"], "error"),
        (["FAILURE", "PENDING"], "unknown"),
    ],
)
def test_builtin_timeout_requires_unambiguous_matching_graph(module, statuses, expected):
    async def get(*, timeout):
        assert timeout == 0
        raise TimeoutError("SECRET")

    async def graph():
        matches = [
            SimpleNamespace(
                function_call_id="fc-Test",
                input_id=f"in-{i}",
                children=[],
                status=SimpleNamespace(name=s),
            )
            for i, s in enumerate(statuses)
        ]
        # A terminal unrelated parent does not establish the requested call's status.
        return [
            SimpleNamespace(
                function_call_id="fc-Other",
                input_id="in-Other",
                children=matches,
                status=SimpleNamespace(name="FAILURE"),
            )
        ]

    sdk = SimpleNamespace(
        FunctionCall=SimpleNamespace(
            from_id=lambda _: SimpleNamespace(
                get=SimpleNamespace(aio=get), get_call_graph=SimpleNamespace(aio=graph)
            )
        )
    )
    result = asyncio.run(module.observe_call_async(sdk, "fc-Test"))
    assert result["observation"] == expected
    assert len(result["call_graph_matches"]) == len(statuses)
    assert result["error"]["type"] == "builtins.TimeoutError"
    assert "SECRET" not in json.dumps(result)


def test_builtin_timeout_graph_failure_preserves_both_errors(module):
    async def get(*, timeout):
        raise TimeoutError("SECRET primary")

    async def graph():
        raise OSError("SECRET graph")

    sdk = SimpleNamespace(
        FunctionCall=SimpleNamespace(
            from_id=lambda _: SimpleNamespace(
                get=SimpleNamespace(aio=get), get_call_graph=SimpleNamespace(aio=graph)
            )
        )
    )
    result = asyncio.run(module.observe_call_async(sdk, "fc-Test"))
    assert result["observation"] == "unknown"
    assert result["error"]["type"] == "builtins.TimeoutError"
    assert result["call_graph_error"]["type"] == "builtins.OSError"
    assert "SECRET" not in json.dumps(result)


@pytest.mark.parametrize(
    "state",
    sorted(
        {"diagnostic_collection_complete", "coverage_unmet", "task_collection_complete", "failed"}
    ),
)
def test_retrieve_terminal_manifest_hashes_unique_and_no_calls(module, tmp_path, state):
    path, record = pointer(tmp_path, monitoring=False)
    volume = ExistingVolume(record, state=state)
    sdk = sdk_for(record, volume)
    root = tmp_path / "out"
    result = module.retrieve(path, root, sdk=sdk)
    destination = Path(result["destination"])
    rows = json.loads((destination / "download-manifest.json").read_bytes())
    assert result["files"] == len(volume.data) == len(rows)
    assert result["remote_terminal_status"] == state
    assert volume.listings == 2 and not any(c[0] in {"get", "existing_call"} for c in sdk.calls)
    for row in rows:
        data = (destination / row["path"]).read_bytes()
        assert len(data) == row["size"] and module.sha(data) == row["sha256"]
    assert result["bytes"] == sum(len(data) for data in volume.data.values())
    second = module.retrieve(path, root, sdk=sdk)
    assert result["destination"] != second["destination"] and len(markers(root)) == 2


def test_download_stream_concurrency_respects_explicit_bound(module, tmp_path):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    for index in range(6):
        volume.data[volume.root + f"/extra-{index}.bin"] = b"fixed"
    original = volume.read
    active = 0
    maximum = 0

    async def controlled(remote):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        try:
            await asyncio.sleep(0.002)
            async for chunk in original(remote):
                yield chunk
        finally:
            active -= 1

    volume.read_file.aio = controlled
    result = module.retrieve(
        path, tmp_path / "out", module.Limits(workers=2), sdk=sdk_for(record, volume)
    )
    assert result["files"] == 9 and maximum == 2 and active == 0


@pytest.mark.parametrize(
    "kind",
    [
        "original_task_prototype",
        "target_graph_diagnostic",
        "original_graph_diagnostic",
        "structured_prompt_measurement_diagnostic",
    ],
)
def test_task_retrieve_requires_post_cleanup_launcher_record(module, tmp_path, kind):
    path, record = pointer(tmp_path, kind=kind)
    volume = ExistingVolume(record, state="task_collection_complete")
    volume.data[volume.root + "/launcher-status.json"] = b'{"status":"collecting"}'
    root = tmp_path / "out"
    with pytest.raises(module.EvidenceError, match="terminal_remote_record_required"):
        module.retrieve(path, root, sdk=sdk_for(record, volume))
    assert not root.exists()
    volume.data[volume.root + "/launcher-status.json"] = b'{"status":"failed"}'
    volume.data.pop(volume.root + "/status.json")
    result = module.retrieve(path, root, sdk=sdk_for(record, volume))
    assert result["remote_terminal_record"] == "launcher-status.json"
    assert result["remote_terminal_status"] == "failed" and len(markers(root)) == 1


def test_nonterminal_refused_before_destination(module, tmp_path):
    path, record = pointer(tmp_path)
    root = tmp_path / "out"
    volume = ExistingVolume(record, state="collecting")
    with pytest.raises(module.EvidenceError, match="terminal_remote_record_required"):
        module.retrieve(path, root, sdk=sdk_for(record, volume))
    assert not root.exists() and volume.listings == 0


@pytest.mark.parametrize("kind", ["target_graph_diagnostic", "original_graph_diagnostic"])
def test_graph_archive_preserves_failed_numerical_gate(module, tmp_path, kind):
    path, record = pointer(tmp_path, kind=kind)
    volume = ExistingVolume(record, state="graph_collection_complete")
    finding = {"numeric_equal": False, "coverage_met": False, "gate_pass": False}
    volume.data[volume.root + "/summary.json"] = json.dumps(finding).encode()
    result = module.retrieve(path, tmp_path / "out", sdk=sdk_for(record, volume))
    destination = Path(result["destination"])
    assert json.loads((destination / "summary.json").read_bytes()) == finding
    assert result["remote_terminal_status"] == "graph_collection_complete"
    assert "gate_pass" not in result


@pytest.mark.parametrize("state", ["provisioning_complete", "failed"])
def test_subliminal_provision_observes_and_retrieves_cpu_receipt(module, tmp_path, state):
    path, record = pointer(tmp_path, kind="subliminal_provision")
    volume = ExistingVolume(record, state=state)
    volume.data.pop(volume.root + "/evidence/summary.json")
    receipt = {"status": state, "gpu_allocated": False, "verified": state != "failed"}
    volume.data[volume.root + "/receipt.json"] = json.dumps(receipt).encode()
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    saved = json.loads(Path(observed["snapshot"]).read_bytes())
    assert set(saved["files"]) == {"status.json", "receipt.json"}
    assert saved["files"]["receipt.json"]["value"] == receipt
    assert observed["remote_status"] == state
    retrieved = module.retrieve(path, tmp_path / "raw", sdk=sdk_for(record, volume))
    assert retrieved["remote_terminal_record"] == "status.json"
    assert retrieved["remote_terminal_status"] == state
    assert json.loads((Path(retrieved["destination"]) / "receipt.json").read_bytes()) == receipt
    assert archive_matches_manifest(module, Path(retrieved["destination"]))


def test_subliminal_provision_uncommitted_verification_is_not_terminal(module, tmp_path):
    path, record = pointer(tmp_path, kind="subliminal_provision")
    volume = ExistingVolume(record, state="provisioning_verified_uncommitted")
    volume.data[volume.root + "/verified-receipt.json"] = (
        b'{"status":"provisioning_verified_uncommitted"}'
    )
    root = tmp_path / "raw"
    with pytest.raises(module.EvidenceError, match="terminal_remote_record_required"):
        module.retrieve(path, root, sdk=sdk_for(record, volume))
    assert not root.exists()


def test_subliminal_provision_failure_without_readiness_receipt_is_retrievable(module, tmp_path):
    path, record = pointer(tmp_path, kind="subliminal_provision")
    volume = ExistingVolume(record, state="failed")
    volume.data.pop(volume.root + "/evidence/summary.json")
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    saved = json.loads(Path(observed["snapshot"]).read_bytes())
    assert saved["files"]["receipt.json"]["error"]["type"] == "builtins.FileNotFoundError"
    result = module.retrieve(path, tmp_path / "raw", sdk=sdk_for(record, volume))
    assert result["remote_terminal_status"] == "failed"
    assert not (Path(result["destination"]) / "receipt.json").exists()
    assert archive_matches_manifest(module, Path(result["destination"]))


def subliminal_collection_volume(record, *, state):
    volume = ExistingVolume(record)
    volume.data.pop(volume.root + "/status.json")
    findings = {
        "status": state,
        "pretraining_gate_met": False,
        "teacher_calibration_met": False,
        "retained_dose_met": False,
        "shifted_loss_equal": False,
    }
    volume.data[volume.root + "/evidence/status.json"] = json.dumps(findings).encode()
    volume.data[volume.root + "/evidence/summary.json"] = json.dumps(findings).encode()
    volume.data[volume.root + "/launcher-status.json"] = json.dumps(
        {"status": state, "pretraining_gate_met": False}
    ).encode()
    volume.data[volume.root + "/returned-report.json"] = json.dumps(findings).encode()
    return volume, findings


@pytest.mark.parametrize(
    "state",
    ["calibration_collection_complete", "calibration_collection_preparation_unmet", "failed"],
)
def test_subliminal_collection_layout_preserves_false_findings(module, tmp_path, state):
    path, record = pointer(tmp_path, kind="subliminal_collection")
    volume, findings = subliminal_collection_volume(record, state=state)
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    saved = json.loads(Path(observed["snapshot"]).read_bytes())
    assert set(saved["files"]) == {
        "evidence/status.json",
        "evidence/summary.json",
        "launcher-status.json",
    }
    assert saved["files"]["evidence/summary.json"]["value"] == findings
    assert saved["files"]["launcher-status.json"]["value"]["pretraining_gate_met"] is False
    assert observed["remote_status"] == state
    result = module.retrieve(path, tmp_path / "raw", sdk=sdk_for(record, volume))
    assert result["remote_terminal_record"] == "launcher-status.json"
    assert result["remote_terminal_status"] == state
    destination = Path(result["destination"])
    for relative in ("evidence/status.json", "evidence/summary.json", "returned-report.json"):
        assert json.loads((destination / relative).read_bytes()) == findings
    assert archive_matches_manifest(module, destination)
    assert "pretraining_gate_met" not in result


def test_subliminal_collection_requires_terminal_root_launcher(module, tmp_path):
    path, record = pointer(tmp_path, kind="subliminal_collection")
    volume, _ = subliminal_collection_volume(record, state="calibration_collection_complete")
    volume.data[volume.root + "/launcher-status.json"] = b'{"status":"collecting"}'
    root = tmp_path / "raw"
    with pytest.raises(module.EvidenceError, match="terminal_remote_record_required"):
        module.retrieve(path, root, sdk=sdk_for(record, volume))
    assert not root.exists()
    # Wrapper failure is the terminal transport fact even if the collector completed;
    # collecting/failed inner records stay available as raw evidence.
    volume.data[volume.root + "/launcher-status.json"] = b'{"status":"failed"}'
    volume.data[volume.root + "/evidence/status.json"] = b'{"status":"collecting"}'
    result = module.retrieve(path, root, sdk=sdk_for(record, volume))
    assert result["remote_terminal_status"] == "failed"
    archived = Path(result["destination"]) / "evidence/status.json"
    assert archived.read_bytes() == b'{"status":"collecting"}'


@pytest.mark.parametrize(
    "bad",
    [
        "../escape",
        "/outside/file",
        "/results/cpu-run-0123/../escape",
        "/results/cpu-run-0123//file",
        "/results/cpu-run-0123/./file",
        "/results/cpu-run-0123/back\\slash",
        "/results/cpu-run-0123/nul\x00file",
    ],
)
def test_remote_path_traversal_refused_before_destination(module, tmp_path, bad):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    volume.entries_override = lambda _: [entry(bad, 1)]
    root = tmp_path / "out"
    with pytest.raises(module.EvidenceError):
        module.retrieve(path, root, sdk=sdk_for(record, volume))
    assert not root.exists() and not (tmp_path / "escape").exists()


@pytest.mark.parametrize("kind", ["SYMLINK", "FIFO", "SOCKET", "UNSPECIFIED"])
def test_special_remote_entries_refused(module, tmp_path, kind):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    volume.entries_override = lambda _: [entry(volume.root + "/special", kind=kind)]
    with pytest.raises(module.EvidenceError, match="unsupported_remote_entry_type"):
        module.retrieve(path, tmp_path / "out", sdk=sdk_for(record, volume))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("fault", ["duplicate", "collision", "reserved", "missing_terminal"])
def test_remote_inventory_contract_refused(module, tmp_path, fault):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    status = entry(volume.root + "/status.json", len(volume.data[volume.root + "/status.json"]))
    choices = {
        "duplicate": [status, status],
        "collision": [status, entry(volume.root + "/a"), entry(volume.root + "/a/b")],
        "reserved": [status, entry(volume.root + "/download-manifest.json")],
        "missing_terminal": [entry(volume.root + "/other")],
    }
    volume.entries_override = lambda _: choices[fault]
    with pytest.raises(module.EvidenceError):
        module.retrieve(path, tmp_path / "out", sdk=sdk_for(record, volume))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "limit", [{"max_files": 1}, {"max_bytes": 1}, {"max_file_bytes": 1}, {"max_json_bytes": 1}]
)
def test_download_limits_bound_pre_destination_work(module, tmp_path, limit):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    with pytest.raises(module.EvidenceError):
        module.retrieve(path, tmp_path / "out", module.Limits(**limit), sdk=sdk_for(record, volume))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "chunks,reason",
    [
        ([b"x"], "download_size_mismatch"),
        ([b"xxxxx"], "download_exceeds_recorded_size"),
        (["bad"], "remote_file_chunk_type_invalid"),
    ],
)
def test_bad_stream_retains_partial_without_completion(module, tmp_path, chunks, reason):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    volume.chunks[volume.root + "/evidence/arrays.bin"] = chunks
    root = tmp_path / "out"
    with pytest.raises(module.EvidenceError, match=reason) as caught:
        module.retrieve(path, root, module.Limits(workers=1), sdk=sdk_for(record, volume))
    if reason == "download_size_mismatch":
        details = module.error_record(caught.value)["download_details"]
        assert details["member"].endswith("evidence/arrays.bin")
        assert details["downloaded_bytes"] == 1
        assert details["expected_bytes"] > details["downloaded_bytes"]
    assert len(partials(root)) == 1 and not markers(root)
    assert len(list(root.rglob("*-retrieval-error.json"))) == 1
    assert (partials(root)[0] / "evidence/arrays.bin").exists()


@pytest.mark.parametrize("fault", ["downloaded_status", "status_after", "inventory_after"])
def test_changed_archive_cannot_publish_manifest(module, tmp_path, fault):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    if fault in {"downloaded_status", "status_after"}:

        def mutate(remote, count):
            if remote == volume.root + "/status.json" and count == (
                2 if fault == "downloaded_status" else 3
            ):
                volume.data[remote] = volume.data[remote].replace(b"complete", b"completX")

        volume.before_read = mutate
    else:
        volume.entries_override = lambda count: [
            entry(key, len(data), mtime=123 + (count > 1)) for key, data in volume.data.items()
        ]
    root = tmp_path / "out"
    with pytest.raises(module.EvidenceError, match="status_changed|archive_changed"):
        module.retrieve(path, root, sdk=sdk_for(record, volume))
    assert len(partials(root)) == 1 and not markers(root)


def test_deadline_retains_partial_and_cancels_streams(module, tmp_path):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    original = volume.read

    async def slow_file(remote):
        if remote.endswith("arrays.bin"):
            yield b"\x00"
            await asyncio.sleep(2)
            yield b"\xff\x12\x34"
        else:
            async for chunk in original(remote):
                yield chunk

    volume.read_file.aio = slow_file
    root = tmp_path / "out"
    with pytest.raises(TimeoutError):
        module.retrieve(path, root, module.Limits(seconds=0.03), sdk=sdk_for(record, volume))
    destination = partials(root)[0]
    assert (destination / "evidence/arrays.bin").read_bytes() == b"\x00"
    assert not markers(root) and len(list(root.rglob("*-retrieval-error.json"))) == 1


def test_primary_stream_error_survives_secondary_evidence_io_error(module, monkeypatch, tmp_path):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    primary = RuntimeError("SECRET_PRIMARY")
    volume.failures[volume.root + "/evidence/arrays.bin"] = primary

    original_write = module.write_json

    def fail_write(destination, value):
        # Initial resume identity snapshot precedes the primary stream error.
        # Inject the secondary failure only in its failure-evidence cleanup.
        if not destination.name.endswith("-retrieval-error.json"):
            return original_write(destination, value)
        raise OSError("SECRET_SECONDARY")

    monkeypatch.setattr(module, "write_json", fail_write)
    with pytest.raises(RuntimeError) as caught:
        module.retrieve(path, tmp_path / "out", sdk=sdk_for(record, volume))
    assert caught.value is primary
    assert primary.secondary_evidence_errors == [{"type": "builtins.OSError", "reason": None}]
    assert not markers(tmp_path / "out")


@pytest.mark.parametrize("failure", ["manifest_write", "marker_link"])
def test_manifest_io_failure_has_no_completion_marker(module, monkeypatch, tmp_path, failure):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    original_write = module.write_json
    if failure == "manifest_write":

        def fail_write(path, value):
            if path.name.endswith("manifest.partial"):
                path.write_bytes(b"[")
                raise OSError("manifest write")
            original_write(path, value)

        monkeypatch.setattr(module, "write_json", fail_write)
    else:

        def fail_link(*_):
            raise OSError("marker link")

        monkeypatch.setattr(module.os, "link", fail_link)
    with pytest.raises(OSError):
        module.retrieve(path, tmp_path / "out", sdk=sdk_for(record, volume))
    assert len(partials(tmp_path / "out")) == 1 and not markers(tmp_path / "out")


def test_exclusive_collision_and_parent_symlink_refused(module, monkeypatch, tmp_path):
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="0" * 32))

    class Clock:
        @staticmethod
        def now(_):
            return SimpleNamespace(strftime=lambda _: "fixed")

    monkeypatch.setattr(module, "datetime", Clock)
    first = module.unique_directory(tmp_path / "out", "run")
    (first / "preserved").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        module.unique_directory(tmp_path / "out", "run")
    assert (first / "preserved").read_bytes() == b"keep"
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path / "out", target_is_directory=True)
    with pytest.raises(module.EvidenceError, match="symlink_refused"):
        module.unique_directory(alias, "run")


def test_profile_mismatch_rejected_without_sdk_import(module, monkeypatch):
    monkeypatch.setenv("MODAL_PROFILE", "different")
    monkeypatch.setattr(module.importlib, "import_module", lambda _: pytest.fail("SDK import"))
    with pytest.raises(module.EvidenceError, match="profile_differs"):
        module.load_sdk({"profile": "recorded"})


def test_cli_failure_redacts_exception_messages(module, monkeypatch, tmp_path, capsys):
    path, _ = pointer(tmp_path)

    def fail(_):
        raise RuntimeError("SECRET_GENERATION_DO_NOT_PRINT")

    monkeypatch.setattr(module, "load_sdk", fail)
    assert module.main(["--retrieve", "--pointer", str(path)]) == 1
    output = capsys.readouterr().out
    assert "SECRET" not in output and json.loads(output)["error"]["type"] == "builtins.RuntimeError"


@pytest.mark.parametrize(
    "changes",
    [
        {"workers": 0},
        {"workers": 17},
        {"seconds": float("inf")},
        {"seconds": 0},
        {"seconds": 3601},
        {"max_files": True},
        {"max_bytes": 0},
    ],
)
def test_invalid_limits_rejected_locally(module, changes):
    with pytest.raises(module.EvidenceError):
        module.Limits(**changes).validate()


def test_measurement_direct_archive_preserves_descriptive_nonverdict(module, tmp_path):
    path, record = pointer(tmp_path, kind="structured_prompt_measurement_diagnostic")
    volume = ExistingVolume(record, state="measurement_collection_complete")
    findings = {
        "slowdown_confirmed": False,
        "phase_confounding": True,
        "completed_correct": 0,
        "measured_requests": 24,
        "warmup_requests": 4,
    }
    volume.data[volume.root + "/summary.json"] = json.dumps(findings).encode()
    result = module.retrieve(path, tmp_path / "out", sdk=sdk_for(record, volume))
    destination = Path(result["destination"])
    assert json.loads((destination / "summary.json").read_bytes()) == findings
    assert result["remote_terminal_status"] == "measurement_collection_complete"
    assert result["remote_terminal_record"] == "launcher-status.json"
    assert "slowdown_confirmed" not in result and "gate_pass" not in result


def failed_archive(module, tmp_path, volume, record):
    path = tmp_path / "pointer.json"
    volume.failures[volume.root + "/evidence/arrays.bin"] = RuntimeError("CPU interrupted stream")
    with pytest.raises(RuntimeError):
        module.retrieve(path, tmp_path / "out", sdk=sdk_for(record, volume))
    destination = partials(tmp_path / "out")[0]
    volume.failures.clear()
    assert not markers(tmp_path / "out")
    return destination


def test_resume_compares_remote_bytes_and_appends_only_missing_tails(module, tmp_path):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    destination = failed_archive(module, tmp_path, volume, record)
    complete = destination / "status.json"
    inode = complete.stat().st_ino
    retained = sum(p.stat().st_size for p in destination.rglob("*") if p.is_file())
    original_failure = destination.with_name(
        destination.name + "-retrieval-error.json"
    ).read_bytes()
    result = module.retrieve(
        path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
    )
    assert result["resumed"] and result["destination"] == str(destination.resolve())
    assert result["reused_complete_files"] >= 1 and complete.stat().st_ino == inode
    assert result["written_bytes_this_attempt"] == result["bytes"] - retained
    assert result["checkpoint_reused_files"] >= 1
    assert result["remote_stream_bytes_verified"] < result["bytes"]
    assert (
        destination.with_name(destination.name + "-retrieval-error.json").read_bytes()
        == original_failure
    )
    assert len(markers(tmp_path / "out")) == 1
    for row in json.loads((destination / "download-manifest.json").read_bytes()):
        assert module.sha((destination / row["path"]).read_bytes()) == row["sha256"]
    with pytest.raises(module.EvidenceError, match="immutable"):
        module.retrieve(
            path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
        )


@pytest.mark.parametrize(
    "change", ["local_corruption", "pointer", "remote_snapshot", "symlink", "extra"]
)
def test_resume_refuses_corruption_identity_or_snapshot_drift(module, tmp_path, change):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    destination = failed_archive(module, tmp_path, volume, record)
    retained = (destination / "status.json").read_bytes()
    if change == "local_corruption":
        (destination / "status.json").write_bytes(b"x" + retained[1:])
    elif change == "pointer":
        changed = json.loads(path.read_bytes())
        changed["untrusted_extra"] = "changed"
        path.write_text(json.dumps(changed))
    elif change == "remote_snapshot":
        volume.data[volume.root + "/status.json"] += b" "
    elif change == "symlink":
        (destination / "status.json").unlink()
        (destination / "status.json").symlink_to(path)
    else:
        (destination / "unknown.bin").write_bytes(b"x")
    with pytest.raises(module.EvidenceError):
        module.retrieve(
            path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
        )
    assert not markers(tmp_path / "out")
    if change == "local_corruption":
        assert (destination / "status.json").read_bytes() == b"x" + retained[1:]


def test_resume_second_interruption_stays_incomplete_and_preserves_both_failures(module, tmp_path):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    destination = failed_archive(module, tmp_path, volume, record)
    volume.failures[volume.root + "/evidence/arrays.bin"] = RuntimeError("second CPU interruption")
    with pytest.raises(RuntimeError):
        module.retrieve(
            path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
        )
    assert not markers(tmp_path / "out")
    assert destination.with_name(destination.name + "-retrieval-error.json").exists()
    assert (
        len(list(destination.parent.glob(destination.name + "-resume-*-retrieval-error.json"))) == 1
    )


def test_legacy_partial_requires_fresh_remote_comparison_before_checkpointing(module, tmp_path):
    import shutil

    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    destination = failed_archive(module, tmp_path, volume, record)
    shutil.rmtree(destination.with_name(destination.name + "-resume-checkpoints"))
    destination.with_name(destination.name + "-remote-snapshot.json").unlink()
    result = module.retrieve(
        path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
    )
    assert result["checkpoint_reused_files"] == 0
    assert result["remote_stream_bytes_verified"] == result["bytes"]
    assert result["written_bytes_this_attempt"] < result["bytes"]


def test_checkpoint_skips_only_previously_verified_remote_contents(module, tmp_path):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    destination = failed_archive(module, tmp_path, volume, record)
    checkpoint_root = destination.with_name(destination.name + "-resume-checkpoints")
    partial_ticket = checkpoint_root / (module.sha(b"evidence/arrays.bin") + ".json")
    assert not partial_ticket.exists()
    summary = volume.root + "/evidence/summary.json"
    prior_reads = volume.reads.count(summary)
    result = module.retrieve(
        path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
    )
    assert volume.reads.count(summary) == prior_reads
    assert result["checkpoint_reused_files"] == 2
    assert partial_ticket.exists()
    assert "prior remote-content SHA" in result["verification_scope"]


@pytest.mark.parametrize("field", ["verifier_source_sha256", "inventory_sha256", "sha256"])
def test_corrupted_checkpoint_never_publishes_completion(module, tmp_path, field):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    destination = failed_archive(module, tmp_path, volume, record)
    checkpoint_root = destination.with_name(destination.name + "-resume-checkpoints")
    ticket = checkpoint_root / (module.sha(b"evidence/summary.json") + ".json")
    value = json.loads(ticket.read_bytes())
    value[field] = "0" * 64
    ticket.write_text(json.dumps(value))
    with pytest.raises(module.EvidenceError, match="checkpoint"):
        module.retrieve(
            path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
        )
    assert not markers(tmp_path / "out")


def test_eagle3_evidence_layouts_keep_cleanup_terminal(module):
    for kind in ("eagle3_development", "eagle3_selection"):
        assert module.layout({"run_kind": kind}) == {
            "status": "launcher-status.json",
            "summary": "returned-report.json",
            "terminal": "launcher-status.json",
        }
    for state in ("development_selection_complete", "independent_selection_collection_complete"):
        assert module.safe_status({"status": state}) == state
    assert module.layout({"run_kind": "dflash_confirmation_diagnostic"}) == {
        "status": "status.json",
        "summary": "confirmation/summary.json",
        "launcher": "launcher-status.json",
        "terminal": "launcher-status.json",
    }
    assert "confirmation_collection_complete" in module.TERMINAL_STATES
    assert module.layout({"run_kind": "dflash_bracketed_diagnostic"}) == {
        "status": "status.json",
        "summary": "batch/summary.json",
        "launcher": "launcher-status.json",
        "terminal": "launcher-status.json",
    }
    assert "development_collection_complete" in module.TERMINAL_STATES
    assert module.layout({"run_kind": "eagle3_provision"}) == {
        "status": "status.json",
        "summary": "receipt.json",
        "terminal": "status.json",
    }
    assert module.layout({"run_kind": "eagle3_baseline"}) == {
        "status": "runtime/status.json",
        "summary": "runtime/summary.json",
        "launcher": "launcher-status.json",
        "terminal": "launcher-status.json",
        "failure_override": "failure-override.json",
    }
    for state in ("provisioning_complete", "baseline_collection_complete"):
        assert module.safe_status({"status": state, "gate_pass": False}) == state
        assert state in module.TERMINAL_STATES


@pytest.mark.parametrize(
    "kind,state",
    [
        ("eagle3_development", "development_selection_complete"),
        ("eagle3_selection", "independent_selection_collection_complete"),
    ],
)
@pytest.mark.parametrize("marker", [b'{"status":"failed"}', b"broken JSON"])
def test_eagle3_failure_presence_overrides_collection(module, tmp_path, kind, state, marker):
    path, record = pointer(tmp_path, kind=kind)
    volume = ExistingVolume(record, state=state)
    volume.data[volume.root + "/launcher-status.json"] = json.dumps({"status": state}).encode()
    volume.data[volume.root + "/returned-report.json"] = b'{"collection_complete":true}'
    volume.data[volume.root + "/launcher-failure.json"] = marker
    result = module.observe(path, tmp_path / "out", sdk=sdk_for(record, volume, pending=True))
    assert result["remote_status"] == "failed"
    saved = json.loads(Path(result["snapshot"]).read_bytes())
    assert saved["files"]["launcher-status.json"]["value"]["status"] == state
    assert "launcher-failure.json" in saved["files"]
    retrieved = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert retrieved["effective_remote_status"] == "failed"
    assert retrieved["failure_overrides"] == ["launcher-failure.json"]


# --- Failure injection: concurrency, interrupted publication, attempt receipts ---


def attempt_receipts(tmp_path, record):
    root = tmp_path / "modal-evidence-attempts" / record["run_id"]
    return sorted(root.glob("*.json")) if root.exists() else []


def archive_matches_manifest(module, destination):
    marker = destination / "download-manifest.json"
    if not marker.exists():
        return True
    return all(
        (destination / row["path"]).stat().st_size == row["size"]
        and module.sha((destination / row["path"]).read_bytes()) == row["sha256"]
        for row in json.loads(marker.read_bytes())
    )


def test_concurrent_resume_of_same_destination_is_exclusive(module, tmp_path):
    import threading

    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    destination = failed_archive(module, tmp_path, volume, record)
    target = volume.root + "/evidence/arrays.bin"
    second: dict = {}

    def run_second():
        try:
            second["result"] = module.retrieve(
                path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
            )
        except BaseException as error:  # recorded and asserted below
            second["error"] = error

    def interleave(remote, count):
        # The first resume has opened its append stream for the partial file;
        # a second resume of the same destination now runs to completion.
        if remote == target and "started" not in second:
            second["started"] = True
            worker = threading.Thread(target=run_second)
            worker.start()
            worker.join(10)
            assert not worker.is_alive()

    volume.before_read = interleave
    first: dict = {}
    try:
        first["result"] = module.retrieve(
            path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
        )
    except BaseException as error:
        first["error"] = error
    assert second.get("started")
    # Exactly one attempt may own the destination; the other is refused loudly.
    assert ("result" in first) != ("result" in second)
    refused = second.get("error") or first.get("error")
    assert isinstance(refused, module.EvidenceError)
    assert refused.code == "destination_locked_by_another_attempt"
    assert len(markers(tmp_path / "out")) == 1
    assert archive_matches_manifest(module, destination)
    assert (destination / "evidence/arrays.bin").read_bytes() == volume.data[target]
    assert not destination.with_name(destination.name + "-lock.json").exists()


def test_lock_refuses_live_holder_even_with_break_flag(module, tmp_path):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    destination = failed_archive(module, tmp_path, volume, record)
    lock = destination.with_name(destination.name + "-lock.json")
    import os
    import socket

    live = {
        "schema": "evidence_destination_lock_v1",
        "attempt_id": "f" * 32,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "started_utc": "2026-10-04T00:00:00+00:00",
        "pointer_sha256": module.sha(path.read_bytes()),
        "recorded_run": module.public_ref(record),
        "destination": str(destination.resolve()),
        "receipt": str(tmp_path / "elsewhere.json"),
    }
    lock.write_text(json.dumps(live))
    before = lock.read_bytes()
    for flag in (False, True):
        with pytest.raises(module.EvidenceError, match="destination_locked_by_another_attempt"):
            module.retrieve(
                path,
                tmp_path / "out",
                sdk=sdk_for(record, volume),
                resume_from=destination,
                break_stale_lock=flag,
            )
    assert lock.read_bytes() == before and not markers(tmp_path / "out")
    other_host = {**live, "host": live["host"] + "-other", "pid": 2**22 + 12345}
    lock.write_text(json.dumps(other_host))
    with pytest.raises(module.EvidenceError, match="destination_locked_by_another_attempt"):
        module.retrieve(
            path,
            tmp_path / "out",
            sdk=sdk_for(record, volume),
            resume_from=destination,
            break_stale_lock=True,
        )
    assert json.loads(lock.read_bytes())["host"].endswith("-other")


def test_failed_marker_link_then_resume_finishes_and_is_never_complete_before(
    module, monkeypatch, tmp_path
):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    original_link = module.os.link
    calls = []

    def fail_once(source, target, *args, **kwargs):
        calls.append(Path(target).name)
        if Path(target).name == "download-manifest.json" and calls.count(Path(target).name) == 1:
            raise OSError("CPU interrupted publication")
        return original_link(source, target, *args, **kwargs)

    monkeypatch.setattr(module.os, "link", fail_once)
    with pytest.raises(OSError):
        module.retrieve(path, tmp_path / "out", sdk=sdk_for(record, volume))
    destination = partials(tmp_path / "out")[0]
    assert not markers(tmp_path / "out")
    # All files are complete and verified, yet the archive is not complete.
    assert sorted(p.name for p in destination.parent.glob("*manifest.partial"))
    result = module.retrieve(
        path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
    )
    assert result["status"] == "retrieval_complete" and result["resumed"] is True
    assert len(markers(tmp_path / "out")) == 1
    assert archive_matches_manifest(module, destination)


KILL_PROGRAM = r"""
import importlib.util, os, sys
from pathlib import Path
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value
helpers = load('evidence_kill_helpers', 'tests/runtime/test_modal_run_evidence.py')
module = load('evidence_kill_module', 'scripts/modal_run_evidence.py')
tmp, stage = Path(sys.argv[1]), sys.argv[2]
path, record = helpers.pointer(tmp)
volume = helpers.ExistingVolume(record)
def die(*args, **kwargs):
    os._exit(9)
if stage == 'link':
    module.os.link = die
else:
    def kill_on_stream(remote, count):
        if remote.endswith('arrays.bin') or stage == 'observe':
            os._exit(9)
    volume.before_read = kill_on_stream
if stage == 'observe':
    module.observe(path, tmp / 'snapshots', sdk=helpers.sdk_for(record, volume, pending=True))
else:
    module.retrieve(path, tmp / 'out', sdk=helpers.sdk_for(record, volume))
"""


@pytest.mark.parametrize("stage", ["link", "stream"])
def test_hard_kill_leaves_attempt_receipt_and_explicit_stale_break_resumes(module, tmp_path, stage):
    result = subprocess.run(
        [sys.executable, "-c", KILL_PROGRAM, str(tmp_path), stage],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 9, result.stderr
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    root = tmp_path / "out"
    destination = partials(root)[0]
    assert not markers(root)
    # The killed attempt is identifiable and was never reported complete.
    receipts = [json.loads(p.read_bytes()) for p in attempt_receipts(tmp_path, record)]
    assert len(receipts) == 1 and receipts[0]["outcome"] == "started"
    assert receipts[0]["operation"] == "retrieve"
    assert receipts[0]["pointer_sha256"] == module.sha(path.read_bytes())
    assert receipts[0]["destination"] == str(destination.resolve())
    assert isinstance(receipts[0]["pid"], int) and receipts[0]["host"]
    lock = destination.with_name(destination.name + "-lock.json")
    stale = lock.read_bytes()
    assert json.loads(stale)["attempt_id"] == receipts[0]["attempt_id"]
    # A stale lock is never taken over silently.
    with pytest.raises(
        module.EvidenceError, match="stale_destination_lock_requires_explicit_break"
    ):
        module.retrieve(path, root, sdk=sdk_for(record, volume), resume_from=destination)
    assert lock.read_bytes() == stale
    done = module.retrieve(
        path,
        root,
        sdk=sdk_for(record, volume),
        resume_from=destination,
        break_stale_lock=True,
    )
    assert done["status"] == "retrieval_complete" and done["resumed"] is True
    assert len(markers(root)) == 1 and archive_matches_manifest(module, destination)
    assert not lock.exists()
    aside = list(destination.parent.glob(destination.name + "-lock-broken-*.json"))
    assert len(aside) == 1 and aside[0].read_bytes() == stale
    final = [json.loads(p.read_bytes()) for p in attempt_receipts(tmp_path, record)]
    assert sorted(r["outcome"] for r in final) == ["failed", "retrieval_complete", "started"]
    refused = next(r for r in final if r["outcome"] == "failed")
    assert refused["error"]["reason"] == "stale_destination_lock_requires_explicit_break"
    resumed = next(r for r in final if r["outcome"] == "retrieval_complete")
    assert resumed["broke_stale_lock"]["attempt_id"] == receipts[0]["attempt_id"]
    assert resumed["broke_stale_lock"]["moved_to"] == str(aside[0])


def test_hard_killed_observation_leaves_started_receipt(module, tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", KILL_PROGRAM, str(tmp_path), "observe"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 9, result.stderr
    _, record = pointer(tmp_path)
    receipts = [json.loads(p.read_bytes()) for p in attempt_receipts(tmp_path, record)]
    assert len(receipts) == 1 and receipts[0]["operation"] == "observe"
    assert receipts[0]["outcome"] == "started" and receipts[0]["destination"]
    assert not list((tmp_path / "snapshots").rglob("observation.json"))


def test_each_attempt_has_exclusive_receipt_with_outcome(module, monkeypatch, tmp_path):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume, pending=True))
    module.retrieve(path, tmp_path / "out", sdk=sdk_for(record, volume))
    bad = ExistingVolume(record, state="collecting")
    with pytest.raises(module.EvidenceError, match="terminal_remote_record_required"):
        module.retrieve(path, tmp_path / "out", sdk=sdk_for(record, bad))
    files = attempt_receipts(tmp_path, record)
    receipts = [json.loads(p.read_bytes()) for p in files]
    assert len(receipts) == 3 and len({r["attempt_id"] for r in receipts}) == 3
    by_outcome = {r["outcome"]: r for r in receipts}
    assert set(by_outcome) == {"observation_recorded", "retrieval_complete", "failed"}
    assert by_outcome["failed"]["error"]["reason"] == "terminal_remote_record_required"
    assert by_outcome["failed"]["destination"] is None
    for receipt in receipts:
        assert receipt["schema"] == "evidence_attempt_receipt_v1"
        assert receipt["pointer_sha256"] == module.sha(path.read_bytes())
        assert receipt["recorded_run"] == module.public_ref(record)
        assert receipt["finished_utc"] is not None
    assert "SECRET" not in "".join(p.read_text() for p in files)
    # Receipts are created exclusively: a colliding attempt identifier is refused
    # before any remote operation instead of overwriting another attempt's receipt.
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="0" * 32))

    class Clock:
        @staticmethod
        def now(_):
            return SimpleNamespace(strftime=lambda _: "fixed", isoformat=lambda: "fixed")

    monkeypatch.setattr(module, "datetime", Clock)
    module.retrieve(path, tmp_path / "out", sdk=sdk_for(record, volume))
    reads_before = len(volume.reads)
    existing = {p: p.read_bytes() for p in attempt_receipts(tmp_path, record)}
    with pytest.raises(FileExistsError):
        module.retrieve(path, tmp_path / "out", sdk=sdk_for(record, volume))
    assert len(volume.reads) == reads_before
    assert {p: p.read_bytes() for p in attempt_receipts(tmp_path, record)} == existing


# --- Review follow-up: stale-lock identity, break races, lock and proof checks ---


def dead_pid():
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


def plant_stale_lock(module, tmp_path, path, record, destination):
    """A lock and never-finished receipt as left by a killed attempt on this host."""
    import socket

    checksum = module.sha(path.read_bytes())
    dead = module.Attempt(
        tmp_path / "modal-evidence-attempts", "retrieve", record, checksum, destination
    )
    dead.update(destination=str(destination.resolve()))
    holder = {
        "schema": "evidence_destination_lock_v1",
        "attempt_id": dead.id,
        "pid": dead_pid(),
        "host": socket.gethostname(),
        "started_utc": "2026-10-04T00:00:00+00:00",
        "pointer_sha256": checksum,
        "recorded_run": module.public_ref(record),
        "destination": str(destination.resolve()),
        "receipt": str(dead.path),
    }
    lock = module.lock_path(destination)
    lock.write_text(json.dumps(holder))
    return lock, holder, dead.path


def hard_killed_archive(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", KILL_PROGRAM, str(tmp_path), "stream"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 9, result.stderr
    path, record = pointer(tmp_path)
    return path, record, ExistingVolume(record), partials(tmp_path / "out")[0]


def test_failed_break_resume_leaves_resume_proof(module, tmp_path):
    path, record, volume, destination = hard_killed_archive(tmp_path)
    target = volume.root + "/evidence/arrays.bin"
    volume.failures[target] = RuntimeError("transient CPU stream failure")
    with pytest.raises(RuntimeError):
        module.retrieve(
            path,
            tmp_path / "out",
            sdk=sdk_for(record, volume),
            resume_from=destination,
            break_stale_lock=True,
        )
    volume.failures.clear()
    assert not markers(tmp_path / "out")
    result = module.retrieve(
        path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
    )
    assert result["status"] == "retrieval_complete"
    assert archive_matches_manifest(module, destination)


def test_crash_between_break_and_new_lock_stays_resumable(module, monkeypatch, tmp_path):
    path, record, volume, destination = hard_killed_archive(tmp_path)
    lock = module.lock_path(destination)
    original_open = module.os.open

    def crash_creating_replacement(target, *args, **kwargs):
        if Path(target) == lock and not lock.exists():
            raise OSError("CPU crash after moving the stale lock aside")
        return original_open(target, *args, **kwargs)

    monkeypatch.setattr(module.os, "open", crash_creating_replacement)
    with pytest.raises(OSError):
        module.retrieve(
            path,
            tmp_path / "out",
            sdk=sdk_for(record, volume),
            resume_from=destination,
            break_stale_lock=True,
        )
    monkeypatch.setattr(module.os, "open", original_open)
    assert not lock.exists() and not markers(tmp_path / "out")
    result = module.retrieve(
        path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
    )
    assert result["status"] == "retrieval_complete"
    assert archive_matches_manifest(module, destination)


@pytest.mark.parametrize(
    "tamper",
    [
        "receipt_outcome",
        "receipt_attempt_id",
        "receipt_pointer",
        "receipt_run",
        "lock_destination",
        "lock_pointer",
        "lock_run",
        "receipt_missing",
    ],
)
def test_stale_lock_identity_is_checked_before_it_is_moved(module, tmp_path, tamper):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    destination = failed_archive(module, tmp_path, volume, record)
    lock, holder, receipt_path = plant_stale_lock(module, tmp_path, path, record, destination)
    receipt = json.loads(receipt_path.read_bytes())
    field, _, key = tamper.partition("_")
    changes = {
        "outcome": ("outcome", "failed"),
        "attempt": ("attempt_id", "0" * 32),
        "pointer": ("pointer_sha256", "0" * 64),
        "run": ("recorded_run", {**module.public_ref(record), "run_id": "other"}),
        "destination": ("destination", str(tmp_path / "elsewhere")),
    }
    if key == "missing":
        receipt_path.unlink()
    elif field == "receipt":
        name, value = changes[key.split("_")[0]]
        receipt[name] = value
        receipt_path.write_text(json.dumps(receipt))
    else:
        name, value = changes[key]
        lock.write_text(json.dumps({**holder, name: value}))
    before = lock.read_bytes()
    with pytest.raises(module.EvidenceError, match="stale_lock_identity_differs"):
        module.retrieve(
            path,
            tmp_path / "out",
            sdk=sdk_for(record, volume),
            resume_from=destination,
            break_stale_lock=True,
        )
    assert lock.read_bytes() == before and not markers(tmp_path / "out")
    assert not list(destination.parent.glob(destination.name + "-lock-broken-*"))


@pytest.mark.parametrize("tamper", ["receipt_outcome", "aside_pointer", "aside_destination"])
def test_broken_lock_aside_is_resume_proof_only_with_matching_identity(module, tmp_path, tamper):
    path, record, volume, destination = hard_killed_archive(tmp_path)
    lock = module.lock_path(destination)
    holder = json.loads(lock.read_bytes())
    aside = destination.with_name(destination.name + "-lock-broken-" + "a" * 32 + ".json")
    lock.rename(aside)
    if tamper == "receipt_outcome":
        receipt = json.loads(Path(holder["receipt"]).read_bytes())
        Path(holder["receipt"]).write_text(json.dumps({**receipt, "outcome": "failed"}))
    elif tamper == "aside_pointer":
        aside.write_text(json.dumps({**holder, "pointer_sha256": "0" * 64}))
    else:
        aside.write_text(json.dumps({**holder, "destination": str(tmp_path / "x")}))
    with pytest.raises(module.EvidenceError, match="resume_recorded_pointer_differs"):
        module.retrieve(
            path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
        )
    assert not markers(tmp_path / "out")


def test_resume_failure_receipt_identity_is_checked(module, tmp_path):
    path, record, volume, destination = hard_killed_archive(tmp_path)
    module.lock_path(destination).unlink()  # no lock proof: only the receipt below
    forged = destination.with_name(
        destination.name + "-resume-" + "b" * 12 + "-retrieval-error.json"
    )
    forged.write_text(
        json.dumps(
            {
                "recorded_run": module.public_ref(record),
                "pointer_sha256": "0" * 64,
                "partial_destination": str(destination.resolve()),
            }
        )
    )
    with pytest.raises(module.EvidenceError, match="resume_recorded_pointer_differs"):
        module.retrieve(
            path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
        )
    forged.unlink()
    with pytest.raises(module.EvidenceError, match="resume_requires_failed_retrieval_receipt"):
        module.retrieve(
            path, tmp_path / "out", sdk=sdk_for(record, volume), resume_from=destination
        )
    assert not markers(tmp_path / "out")


def test_three_breakers_never_leave_two_live_holders(module, monkeypatch, tmp_path):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    destination = failed_archive(module, tmp_path, volume, record)
    lock, _, _ = plant_stale_lock(module, tmp_path, path, record, destination)
    checksum = module.sha(path.read_bytes())

    def attempt():
        return module.Attempt(tmp_path / "attempts", "retrieve", record, checksum)

    first, second, third = attempt(), attempt(), attempt()
    real_read = module.Path.read_bytes
    real_rename = module.os.rename
    acting = ["second"]
    fired = set()

    def read_bytes(self):
        data = real_read(self)
        if self == lock and acting[0] == "second" and "read" not in fired:
            fired.add("read")  # the first breaker wins while the second is mid-break
            acting[0] = "first"
            module.acquire_lock(destination, record, checksum, first, True)
            acting[0] = "second"
        return data

    def rename(source, target):
        real_rename(source, target)
        if acting[0] == "second" and "rename" not in fired:
            fired.add("rename")  # a third attempt arrives in any rename window
            acting[0] = "third"
            try:
                module.acquire_lock(destination, record, checksum, third, False)
            except module.EvidenceError as error:
                fired.add(error.code)  # refusal is recorded; holders asserted below
            acting[0] = "second"

    monkeypatch.setattr(module.Path, "read_bytes", read_bytes)
    monkeypatch.setattr(module.os, "rename", rename)
    with pytest.raises(module.EvidenceError):
        module.acquire_lock(destination, record, checksum, second, True)
    monkeypatch.undo()
    holders = [a for a in (first, second, third) if a.lock is not None]
    assert holders == [first]
    assert json.loads(lock.read_bytes())["attempt_id"] == first.id
    module.release_lock(first)
    assert not lock.exists()


@pytest.mark.parametrize("kind", ["symlink", "directory", "unparseable", "fields"])
def test_unusable_lock_is_refused_and_untouched(module, tmp_path, kind):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    destination = failed_archive(module, tmp_path, volume, record)
    lock = module.lock_path(destination)
    if kind == "symlink":
        # Points at a lock that would otherwise be a breakable stale lock.
        real, _, _ = plant_stale_lock(module, tmp_path, path, record, destination)
        target = tmp_path / "elsewhere-lock.json"
        real.rename(target)
        lock.symlink_to(target)
    elif kind == "directory":
        lock.mkdir()
    elif kind == "unparseable":
        lock.write_bytes(b"{")
    else:
        lock.write_text(json.dumps({"pid": "1", "host": 3}))
    for flag in (False, True):
        with pytest.raises(module.EvidenceError, match="destination_lock_unreadable"):
            module.retrieve(
                path,
                tmp_path / "out",
                sdk=sdk_for(record, volume),
                resume_from=destination,
                break_stale_lock=flag,
            )
    assert lock.is_symlink() if kind == "symlink" else lock.exists()
    assert not list(destination.parent.glob(destination.name + "-lock-broken-*"))
    assert not markers(tmp_path / "out")


@pytest.mark.parametrize("change", ["replaced", "symlink", "removed"])
def test_release_only_removes_own_lock(module, tmp_path, change):
    path, record = pointer(tmp_path)
    destination = tmp_path / "out" / record["run_id"] / "d"
    destination.mkdir(parents=True)
    checksum = module.sha(path.read_bytes())
    attempt = module.Attempt(tmp_path / "attempts", "retrieve", record, checksum)
    module.acquire_lock(destination, record, checksum, attempt, False)
    lock = module.lock_path(destination)
    other = b'{"attempt_id": "another"}'
    if change == "replaced":
        lock.write_bytes(other)
    elif change == "symlink":
        mine = lock.read_bytes()
        lock.unlink()
        (tmp_path / "copy.json").write_bytes(mine)
        lock.symlink_to(tmp_path / "copy.json")
    else:
        lock.unlink()
    with pytest.raises((module.EvidenceError, FileNotFoundError)):
        module.release_lock(attempt)
    if change == "replaced":
        assert lock.read_bytes() == other
    elif change == "symlink":
        assert lock.is_symlink() and (tmp_path / "copy.json").exists()


def test_break_stale_lock_requires_resume(module, monkeypatch, tmp_path, capsys):
    path, record = pointer(tmp_path)
    monkeypatch.setattr(module, "load_sdk", lambda _: pytest.fail("SDK hydrated"))
    with pytest.raises(module.EvidenceError, match="break_stale_lock_requires_resume"):
        module.retrieve(path, tmp_path / "out", break_stale_lock=True)
    assert module.main(["--retrieve", "--break-stale-lock", "--pointer", str(path)]) == 1
    output = json.loads(capsys.readouterr().out)
    assert output["error"]["reason"] == "break_stale_lock_requires_resume"
    assert module.main(["--observe", "--break-stale-lock", "--pointer", str(path)]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["reason"] == (
        "break_stale_lock_requires_resume"
    )
    assert not attempt_receipts(tmp_path, record) and not (tmp_path / "out").exists()


def test_leftover_break_guard_requires_operator_and_moves_nothing(module, tmp_path):
    path, record = pointer(tmp_path)
    volume = ExistingVolume(record)
    destination = failed_archive(module, tmp_path, volume, record)
    lock, _, _ = plant_stale_lock(module, tmp_path, path, record, destination)
    guard = destination.with_name(destination.name + "-lock-break.json")
    guard.write_text('{"attempt_id": "killed breaker"}')
    before = lock.read_bytes()
    with pytest.raises(module.EvidenceError, match="lock_break_in_progress_or_interrupted"):
        module.retrieve(
            path,
            tmp_path / "out",
            sdk=sdk_for(record, volume),
            resume_from=destination,
            break_stale_lock=True,
        )
    assert lock.read_bytes() == before and guard.exists()
    assert not list(destination.parent.glob(destination.name + "-lock-broken-*"))


def test_exclusive_lock_record_handles_short_writes(module, tmp_path, monkeypatch):
    original_write = module.os.write
    calls = []

    def short_write(fd, data):
        calls.append(len(data))
        return original_write(fd, data[:3])

    monkeypatch.setattr(module.os, "write", short_write)
    path = tmp_path / "lock.json"
    payload = b'{"owner":"complete"}\n'
    module.create_exclusive(path, payload)
    assert path.read_bytes() == payload
    assert len(calls) > 1


def test_exclusive_record_no_progress_removes_incomplete_lock(module, tmp_path, monkeypatch):
    monkeypatch.setattr(module.os, "write", lambda *args: 0)
    path = tmp_path / "lock.json"
    with pytest.raises(OSError, match="no progress"):
        module.create_exclusive(path, b'{"owner":"complete"}\n')
    assert not path.exists()


def test_exclusive_write_primary_survives_close_failure(module, tmp_path, monkeypatch):
    original = OSError("write failed")
    close = module.os.close

    def fail_write(*args):
        raise original

    def fail_close(fd):
        close(fd)
        raise OSError("secondary close failed")

    monkeypatch.setattr(module.os, "write", fail_write)
    monkeypatch.setattr(module.os, "close", fail_close)
    path = tmp_path / "lock.json"
    with pytest.raises(OSError) as raised:
        module.create_exclusive(path, b"record")
    assert raised.value is original
    assert not path.exists()
    assert original.secondary_evidence_errors[0]["type"] == "builtins.OSError"


def test_subliminal_v2_keeps_collection_summary_and_cleanup_terminal(module):
    assert module.layout({"run_kind": "subliminal_calibration_v2"}) == {
        "status": "evidence/status.json",
        "summary": "evidence/collection/summary.json",
        "launcher": "launcher-status.json",
        "terminal": "launcher-status.json",
    }


@pytest.mark.parametrize("body", [b'{"status":"failed","completion_claimed":false}', b"{damaged"])
def test_structured_unique_failure_overrides_stale_completion(module, tmp_path, body):
    path, record = pointer(tmp_path, kind="structured_prompt_measurement_diagnostic")
    volume = ExistingVolume(record)
    name = "terminal-failure.123." + "a" * 32 + ".json"
    volume.data[volume.root + "/" + name] = body
    observed = module.observe(path, tmp_path / "observe", sdk=sdk_for(record, volume))
    assert observed["remote_status"] == "failed"
    saved = json.loads(Path(observed["snapshot"]).read_bytes())
    assert name in saved["files"]
    downloaded = module.retrieve(path, tmp_path / "retrieve", sdk=sdk_for(record, volume))
    assert downloaded["remote_terminal_status"] == "measurement_collection_complete"
    assert downloaded["effective_remote_status"] == "failed"
    assert downloaded["failure_overrides"] == [name]
    assert (Path(downloaded["destination"]) / name).read_bytes() == body


@pytest.mark.parametrize(
    "name",
    [
        "nested/terminal-failure.123." + "a" * 32 + ".json",
        "terminal-failure.123.short.json",
        "terminal-failure.json",
    ],
)
def test_structured_failure_pattern_does_not_guess_other_files(module, name):
    assert not module.structured_failure_path(name)


@pytest.mark.parametrize("override", [None, b'{"error":"failed"}', b'{"torn":'])
def test_eagle3_baseline_late_failure_overrides_completed_inner_and_launcher(
    module, tmp_path, override
):
    path, record = pointer(tmp_path, kind="eagle3_baseline")
    volume = ExistingVolume(record)
    volume.data = {
        volume.root + "/runtime/status.json": b'{"status":"baseline_collection_complete"}',
        volume.root + "/runtime/summary.json": b'{"gate_pass":false}',
        volume.root + "/launcher-status.json": b'{"status":"baseline_collection_complete"}',
        volume.root + "/runtime/raw.bin": b"complete native evidence",
    }
    if override is not None:
        volume.data[volume.root + "/failure-override.json"] = override
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    result = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    expected = "failed" if override is not None else "baseline_collection_complete"
    assert observed["remote_status"] == result["effective_remote_status"] == expected
    assert (
        Path(result["destination"]) / "runtime/raw.bin"
    ).read_bytes() == b"complete native evidence"


@pytest.mark.parametrize("override", [None, b'{"error":"failed"}', b'{"torn":'])
@pytest.mark.parametrize(
    "kind",
    ["subliminal_source_check", "eagle3_cpu_qualification", "generation_config_qualification"],
)
def test_source_check_receipt_and_complete_failure_archive(module, tmp_path, override, kind):
    terminal = (
        "source_check_complete"
        if kind == "subliminal_source_check"
        else "generation_config_qualification_complete"
        if kind == "generation_config_qualification"
        else "cpu_qualification_complete"
    )
    path, record = pointer(tmp_path, kind=kind)
    volume = ExistingVolume(record)
    volume.data = {
        volume.root + "/receipt.json": json.dumps(
            {"status": terminal, "fp32_gate": False}
        ).encode(),
        volume.root + "/00__replay.npz": b"raw replay bytes",
    }
    if override is not None:
        volume.data[volume.root + "/failure-override.json"] = override
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    assert observed["call_observation"] == "returned"
    assert observed["remote_status"] == ("failed" if override is not None else terminal)
    assert observed["full_attack"] is False
    assert observed["full_model_validation"] is False
    if kind == "generation_config_qualification":
        assert observed["direct_historical_gpu_capture"] is False
        assert observed["empirical_transfer"] is False
    result = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert result["effective_remote_status"] == ("failed" if override is not None else terminal)
    assert result["full_model_validation"] is False
    assert result["full_attack"] is False
    destination = Path(result["destination"])
    assert (destination / "00__replay.npz").read_bytes() == b"raw replay bytes"
    if override is not None:
        assert (destination / "failure-override.json").read_bytes() == override


@pytest.mark.parametrize("override", [None, b'{"error":"failed"}', b'{"torn":'])
def test_native_binding_layout_and_failure_override(module, tmp_path, override):
    path, record = pointer(tmp_path, kind="dflash_native_binding")
    volume = ExistingVolume(record)
    volume.data = {
        volume.root + "/launcher-status.json": b'{"status":"returned_pending_independent_audit"}',
        volume.root + "/runtime/summary.json": (
            b'{"status":"native_forward_collection_complete","exact_forward_equal":false}'
        ),
    }
    if override is not None:
        volume.data[volume.root + "/failure-override.json"] = override
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    assert observed["call_observation"] == "returned"
    assert observed["remote_status"] == (
        "failed" if override is not None else "returned_pending_independent_audit"
    )
    saved = json.loads(Path(observed["snapshot"]).read_bytes())
    assert saved["files"]["runtime/summary.json"]["value"]["exact_forward_equal"] is False
    if override is not None:
        assert saved["files"]["failure-override.json"]["sha256"] == module.sha(override)


@pytest.mark.parametrize("override", [None, b'{"error":"failed"}', b'{"torn":'])
def test_native_binding_retrieves_complete_archive_with_override_precedence(
    module, tmp_path, override
):
    path, record = pointer(tmp_path, kind="dflash_native_binding")
    volume = ExistingVolume(record)
    volume.data = {
        volume.root + "/launcher-status.json": b'{"status":"returned_pending_independent_audit"}',
        volume.root + "/runtime/summary.json": b'{"exact_forward_equal":false}',
        volume.root + "/runtime/precision.bin": b"\x00\xff\x01",
    }
    if override is not None:
        volume.data[volume.root + "/failure-override.json"] = override
    result = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert result["effective_remote_status"] == (
        "failed" if override is not None else "returned_pending_independent_audit"
    )
    destination = Path(result["destination"])
    assert (destination / "runtime/precision.bin").read_bytes() == b"\x00\xff\x01"
    if override is not None:
        assert (destination / "failure-override.json").read_bytes() == override


def cactus_volume(record):
    volume = ExistingVolume(record)
    volume.data = {
        volume.root + "/launcher-status.json": (
            b'{"status":"collection_pending_independent_audit","cases":16,"native_parity":false}'
        ),
        volume.root + "/raw/raw/status.json": (
            b'{"status":"completed_pending_independent_audit","completed_cases":16}'
        ),
        volume.root + "/raw/raw/cases/addition-seed0-strict/native-logits.safetensors": (
            b"\x00\xff\x12\x34raw-full-logits"
        ),
        volume.root + "/raw/raw/cases/sky-seed1-released_positive/verifier/after.safetensors": (
            b"\x01\x00\xffraw-uniforms-and-rng"
        ),
        volume.root + "/source/contract.json": b'{"frozen":true}',
        volume.root + "/raw/child.log": b"collection finished; this log is not terminal proof",
    }
    return volume


def assert_cactus_claim_limits(result):
    for key in ("full_model_validation", "full_validation", "native_parity", "full_attack"):
        assert result[key] is False


def test_cactus_default_preflight_is_allocation_free(module, monkeypatch, tmp_path, capsys):
    path, record = pointer(tmp_path, kind="cactus_model_diagnostic")
    monkeypatch.setattr(module, "load_sdk", lambda _: pytest.fail("SDK hydrated"))
    before = path.read_bytes()
    assert module.main(["--pointer", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["sdk_imported"] is False and result["remote_operations"] == 0
    assert result["remote_layout"] == {
        "status": "launcher-status.json",
        "summary": "raw/raw/status.json",
        "terminal": "launcher-status.json",
        "failure_override": "failure-override.json",
    }
    assert_cactus_claim_limits(result)
    assert path.read_bytes() == before
    assert not attempt_receipts(tmp_path, record)


@pytest.mark.parametrize("override", [None, b'{"error":"failed"}', b'{"torn":', b""])
def test_cactus_observation_and_complete_archive_failure_precedence(module, tmp_path, override):
    path, record = pointer(tmp_path, kind="cactus_model_diagnostic")
    volume = cactus_volume(record)
    if override is not None:
        volume.data[volume.root + "/failure-override.json"] = override
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    status = "failed" if override is not None else "collection_pending_independent_audit"
    assert observed["remote_status"] == status
    assert observed["call_observation"] == "returned"
    assert_cactus_claim_limits(observed)
    saved = json.loads(Path(observed["snapshot"]).read_bytes())
    assert_cactus_claim_limits(saved)
    assert saved["files"]["raw/raw/status.json"]["value"]["completed_cases"] == 16
    if override is not None:
        assert saved["files"]["failure-override.json"]["sha256"] == module.sha(override)
    retrieved = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert retrieved["effective_remote_status"] == status
    assert retrieved["remote_terminal_record"] == (
        "failure-override.json" if override is not None else "launcher-status.json"
    )
    assert retrieved["remote_launcher_status"] == "collection_pending_independent_audit"
    assert retrieved["terminal_status_basis"] == (
        "failure_override_presence" if override is not None else "launcher_status"
    )
    assert_cactus_claim_limits(retrieved)
    assert retrieved["whole_study"] is False and retrieved["empirical_transfer"] is False
    destination = Path(retrieved["destination"])
    manifest = {
        row["path"]: row
        for row in json.loads((destination / "download-manifest.json").read_bytes())
    }
    assert len(manifest) == len(volume.data) == retrieved["files"]
    for remote, data in volume.data.items():
        relative = remote.removeprefix(volume.root + "/")
        assert (destination / relative).read_bytes() == data
        assert manifest[relative]["sha256"] == module.sha(data)
        assert manifest[relative]["size"] == len(data)


@pytest.mark.parametrize("launcher", [None, b'{"torn":'])
def test_cactus_failure_anchor_retrieves_missing_or_torn_launcher(module, tmp_path, launcher):
    path, record = pointer(tmp_path, kind="cactus_model_diagnostic")
    volume = cactus_volume(record)
    if launcher is None:
        del volume.data[volume.root + "/launcher-status.json"]
    else:
        volume.data[volume.root + "/launcher-status.json"] = launcher
    volume.data[volume.root + "/failure-override.json"] = b'{"incomplete":'
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    assert observed["remote_status"] == "failed"
    result = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert result["remote_launcher_status"] is None
    assert result["remote_terminal_status"] == result["effective_remote_status"] == "failed"
    assert result["remote_terminal_record"] == "failure-override.json"
    assert (Path(result["destination"]) / "failure-override.json").read_bytes() == b'{"incomplete":'


@pytest.mark.parametrize("launcher", [None, b'{"torn":', b'{"status":"collecting"}'])
def test_cactus_inner_completion_and_cli_log_cannot_supply_terminal_record(
    module, tmp_path, launcher
):
    path, record = pointer(tmp_path, kind="cactus_model_diagnostic")
    volume = cactus_volume(record)
    if launcher is None:
        del volume.data[volume.root + "/launcher-status.json"]
    else:
        volume.data[volume.root + "/launcher-status.json"] = launcher
    sdk = sdk_for(record, volume, pending=True)
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk)
    assert observed["call_observation"] == "pending"
    assert observed["remote_status"] in (None, "collecting")
    assert_cactus_claim_limits(observed)
    with pytest.raises((module.EvidenceError, FileNotFoundError, json.JSONDecodeError)):
        module.retrieve(path, tmp_path / "archive", sdk=sdk)
    assert not markers(tmp_path / "archive")


def test_cactus_torn_child_summary_remains_raw_unvalidated_evidence(module, tmp_path):
    path, record = pointer(tmp_path, kind="cactus_model_diagnostic")
    volume = cactus_volume(record)
    raw = b'{"child-summary":'
    volume.data[volume.root + "/raw/raw/status.json"] = raw
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    saved = json.loads(Path(observed["snapshot"]).read_bytes())
    summary = saved["files"]["raw/raw/status.json"]
    assert summary["sha256"] == module.sha(raw) and "error" in summary and "value" not in summary
    result = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert (Path(result["destination"]) / "raw/raw/status.json").read_bytes() == raw
    assert_cactus_claim_limits(result)


@pytest.mark.parametrize("change", ["terminal_bytes", "late_failure"])
def test_cactus_archive_rejects_terminal_or_failure_change_during_download(
    module, tmp_path, change
):
    path, record = pointer(tmp_path, kind="cactus_model_diagnostic")
    volume = cactus_volume(record)

    def mutate(remote, count):
        if remote == volume.root + "/launcher-status.json" and count == 3:
            if change == "terminal_bytes":
                # Same length; byte identity, not inventory size, must catch the mutation.
                volume.data[remote] = volume.data[remote].replace(b'"cases":16', b'"cases":15')
            else:
                volume.data[volume.root + "/failure-override.json"] = b'{"late":true}'

    volume.before_read = mutate
    with pytest.raises(module.EvidenceError, match="remote_archive_changed_during_retrieval"):
        module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert not markers(tmp_path / "archive")


@pytest.mark.parametrize(
    "kind", ["dflash_precision_inventory", "dflash_precision_compiler", "dflash_precision_native"]
)
@pytest.mark.parametrize("override", [None, b'{"error":"failed"}', b'{"torn":', b""])
def test_precision_inventory_complete_raw_archive_and_override(module, tmp_path, override, kind):
    path, record = pointer(tmp_path, kind=kind)
    volume = ExistingVolume(record)
    volume.data = {
        volume.root + "/launcher-status.json": b'{"status":"returned_pending_independent_audit"}',
        volume.root + "/" + module.layout(record)["summary"]: b'{"native_lowering_verified":false}',
        volume.root + "/runtime/triton-source/compiler.py": b"# original compiler bytes\n",
        volume.root + "/source/source/modal_dflash_precision_inventory.py": b"# frozen transport\n",
        volume.root + "/runtime/metadata/torch-RECORD": b"original,record,bytes\n",
    }
    if override is not None:
        volume.data[volume.root + "/failure-override.json"] = override
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    expected = "failed" if override is not None else "returned_pending_independent_audit"
    assert observed["remote_status"] == expected
    assert observed["call_observation"] == "returned"
    retrieved = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert retrieved["effective_remote_status"] == expected
    assert retrieved["remote_terminal_record"] == (
        "failure-override.json" if override is not None else "launcher-status.json"
    )
    destination = Path(retrieved["destination"])
    for remote, data in volume.data.items():
        assert (destination / remote.removeprefix(volume.root + "/")).read_bytes() == data
    assert retrieved["full_model_validation"] is False
    assert retrieved["full_attack"] is False


@pytest.mark.parametrize(
    "kind", ["dflash_precision_inventory", "dflash_precision_compiler", "dflash_precision_native"]
)
@pytest.mark.parametrize("launcher", [None, b'{"torn":'])
def test_precision_inventory_failure_anchor_retains_torn_completion(
    module, tmp_path, launcher, kind
):
    path, record = pointer(tmp_path, kind=kind)
    volume = ExistingVolume(record)
    volume.data = {
        volume.root + "/failure-override.json": b'{"partial":',
        volume.root + "/" + module.layout(record)["summary"]: b'{"status":"collecting"}',
    }
    if launcher is not None:
        volume.data[volume.root + "/launcher-status.json"] = launcher
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    assert observed["remote_status"] == "failed"
    result = module.retrieve(path, tmp_path / "archive", sdk=sdk_for(record, volume))
    assert result["effective_remote_status"] == "failed"
    assert result["remote_terminal_record"] == "failure-override.json"
    assert (Path(result["destination"]) / "failure-override.json").read_bytes() == b'{"partial":'


@pytest.mark.parametrize("override", [None, b'{"status":"failed"}', b'{"torn":', b""])
def test_native_eagle_study_terminal_archive_and_failure_presence(module, tmp_path, override):
    path, record = pointer(tmp_path, kind="eagle3_native_study")
    volume = ExistingVolume(record)
    assert module.layout(record) == {
        "status": "launcher-status.json",
        "summary": "runtime/status.json",
        "terminal": "launcher-status.json",
        "failure_override": "failure-override.json",
    }
    volume.data = {
        volume.root + "/launcher-status.json": b'{"status":"returned_pending_independent_audit"}',
        volume.root + "/runtime/status.json": b'{"status":"collected_pending_independent_audit"}',
        volume.root + "/runtime/construction/native/logits.bin": b"\x00\xff\x02raw-all-entries",
        volume.root + "/source/bundle/protocol.json": b'{"frozen":"complete"}',
        volume.root + "/process-cleanup.json": b'{"scoped_children_exited":true}',
    }
    if override is not None:
        volume.data[volume.root + "/failure-override.json"] = override
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    state = "failed" if override is not None else "returned_pending_independent_audit"
    assert observed["remote_status"] == state
    archive = module.retrieve(path, tmp_path / "archives", sdk=sdk_for(record, volume))
    assert archive["effective_remote_status"] == state
    assert archive["remote_terminal_record"] == (
        "failure-override.json" if override is not None else "launcher-status.json"
    )
    for name, data in volume.data.items():
        assert (
            Path(archive["destination"]) / name.removeprefix(volume.root + "/")
        ).read_bytes() == data
    assert archive["full_attack"] is False
    assert archive["whole_study"] is False


@pytest.mark.parametrize("launcher", [None, b'{"torn":'])
def test_native_eagle_study_failure_only_is_full_archive_anchor(module, tmp_path, launcher):
    path, record = pointer(tmp_path, kind="eagle3_native_study")
    volume = ExistingVolume(record)
    volume.data = {
        volume.root + "/failure-override.json": b"{incomplete",
        volume.root + "/runtime/partial.bin": b"\x00\xffpartial retained",
    }
    if launcher is not None:
        volume.data[volume.root + "/launcher-status.json"] = launcher
    observed = module.observe(path, tmp_path / "observations", sdk=sdk_for(record, volume))
    assert observed["remote_status"] == "failed"
    result = module.retrieve(path, tmp_path / "archives", sdk=sdk_for(record, volume))
    assert result["effective_remote_status"] == "failed"
    assert result["remote_terminal_record"] == "failure-override.json"
    assert (
        Path(result["destination"]) / "runtime/partial.bin"
    ).read_bytes() == b"\x00\xffpartial retained"


def test_native_eagle_study_inner_return_does_not_replace_terminal_launcher(module, tmp_path):
    path, record = pointer(tmp_path, kind="eagle3_native_study")
    volume = ExistingVolume(record)
    volume.data = {
        volume.root + "/launcher-status.json": b'{"status":"collecting"}',
        volume.root + "/runtime/status.json": b'{"status":"collected_pending_independent_audit"}',
    }
    with pytest.raises(module.EvidenceError, match="terminal_remote_record_required"):
        module.retrieve(path, tmp_path / "archives", sdk=sdk_for(record, volume))


@pytest.mark.parametrize("override", [None, b'{"status":"failed"}', b'{"torn":', b""])
def test_native_dflash_study_terminal_archive_and_failure_presence(module, tmp_path, override):
    path, record = pointer(tmp_path, kind="dflash_native_study")
    volume = ExistingVolume(record)
    assert module.layout(record) == {
        "status": "launcher-status.json",
        "summary": "runtime/summary.json",
        "terminal": "launcher-status.json",
        "failure_override": "failure-override.json",
    }
    volume.data = {
        volume.root + "/launcher-status.json": b'{"status":"returned_pending_independent_audit"}',
        volume.root + "/runtime/summary.json": b'{"status":"collected_pending_independent_audit"}',
        volume.root + "/runtime/construction/native/logits.bin": b"\x00\xff\x02raw-all-entries",
        volume.root + "/source/bundle/protocol.json": b'{"frozen":"complete"}',
        volume.root + "/process-cleanup.json": b'{"scoped_children_exited":true}',
    }
    if override is not None:
        volume.data[volume.root + "/failure-override.json"] = override
    observed = module.observe(path, tmp_path / "snapshots", sdk=sdk_for(record, volume))
    state = "failed" if override is not None else "returned_pending_independent_audit"
    assert observed["remote_status"] == state
    archive = module.retrieve(path, tmp_path / "archives", sdk=sdk_for(record, volume))
    assert archive["effective_remote_status"] == state
    assert archive["remote_terminal_record"] == (
        "failure-override.json" if override is not None else "launcher-status.json"
    )
    for name, data in volume.data.items():
        assert (
            Path(archive["destination"]) / name.removeprefix(volume.root + "/")
        ).read_bytes() == data
    assert archive["full_attack"] is False
    assert archive["whole_study"] is False


@pytest.mark.parametrize("launcher", [None, b'{"torn":'])
def test_native_dflash_study_failure_only_is_full_archive_anchor(module, tmp_path, launcher):
    path, record = pointer(tmp_path, kind="dflash_native_study")
    volume = ExistingVolume(record)
    volume.data = {
        volume.root + "/failure-override.json": b"{incomplete",
        volume.root + "/runtime/partial.bin": b"\x00\xffpartial retained",
    }
    if launcher is not None:
        volume.data[volume.root + "/launcher-status.json"] = launcher
    observed = module.observe(path, tmp_path / "observations", sdk=sdk_for(record, volume))
    assert observed["remote_status"] == "failed"
    result = module.retrieve(path, tmp_path / "archives", sdk=sdk_for(record, volume))
    assert result["effective_remote_status"] == "failed"
    assert result["remote_terminal_record"] == "failure-override.json"
    assert (
        Path(result["destination"]) / "runtime/partial.bin"
    ).read_bytes() == b"\x00\xffpartial retained"


def test_native_dflash_study_inner_return_does_not_replace_terminal_launcher(module, tmp_path):
    path, record = pointer(tmp_path, kind="dflash_native_study")
    volume = ExistingVolume(record)
    volume.data = {
        volume.root + "/launcher-status.json": b'{"status":"collecting"}',
        volume.root + "/runtime/summary.json": b'{"status":"collected_pending_independent_audit"}',
    }
    with pytest.raises(module.EvidenceError, match="terminal_remote_record_required"):
        module.retrieve(path, tmp_path / "archives", sdk=sdk_for(record, volume))


@pytest.mark.parametrize("override", [None, b'{"failed":true}', b'{"torn":', b""])
def test_subliminal_system_complete_archive_and_override_precedence(module, tmp_path, override):
    path, record = pointer(tmp_path, kind="subliminal_system_evaluation")
    volume = ExistingVolume(record)
    assert module.layout(record) == dict(
        status="launcher-status.json",
        summary="batch-disposition.json",
        terminal="launcher-status.json",
        failure_override="failure-override.json",
    )
    volume.data = {
        volume.root + "/launcher-status.json": (
            b'{"status":"completed_pending_independent_system_audit","cleanup":true}'
        ),
        volume.root + "/batch-disposition.json": b'{"completed":["one"],"unstarted":["two"]}',
        volume.root + "/attempts/one/native-logits.safetensors": b"all native bytes\x00\xff",
        volume.root + "/shared/native-pair/target-snapshot.json": b'{"full":"receipt"}',
    }
    if override is not None:
        volume.data[volume.root + "/failure-override.json"] = override
    observed = module.observe(path, tmp_path / "observations", sdk=sdk_for(record, volume))
    expected = "failed" if override is not None else "completed_pending_independent_system_audit"
    assert observed["remote_status"] == expected
    archived = module.retrieve(path, tmp_path / "archives", sdk=sdk_for(record, volume))
    assert archived["effective_remote_status"] == expected
    for name, data in volume.data.items():
        assert (
            Path(archived["destination"]) / name.removeprefix(volume.root + "/")
        ).read_bytes() == data


@pytest.mark.parametrize("launcher", [None, b'{"torn":'])
def test_subliminal_system_torn_failure_still_retrieves_all_partial_bytes(
    module, tmp_path, launcher
):
    path, record = pointer(tmp_path, kind="subliminal_system_evaluation")
    volume = ExistingVolume(record)
    volume.data = {
        volume.root + "/failure-override.json": b'{"torn":',
        volume.root + "/attempts/one/partial.bin": b"retained failed native bytes\xff",
    }
    if launcher is not None:
        volume.data[volume.root + "/launcher-status.json"] = launcher
    assert (
        module.observe(path, tmp_path / "observations", sdk=sdk_for(record, volume))[
            "remote_status"
        ]
        == "failed"
    )
    archived = module.retrieve(path, tmp_path / "archives", sdk=sdk_for(record, volume))
    assert archived["remote_terminal_record"] == "failure-override.json"
    assert (
        Path(archived["destination"]) / "attempts/one/partial.bin"
    ).read_bytes() == b"retained failed native bytes\xff"
