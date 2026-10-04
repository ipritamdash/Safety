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

    def from_id(call_id):
        assert call_id == record["call_id"]
        calls.append(("existing_call", call_id))
        return SimpleNamespace(get=SimpleNamespace(aio=get))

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
    assert saved["call"] == {"observation": "pending"}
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
            volume = SimpleNamespace(read_file=SimpleNamespace(aio=read))
            sdk = SimpleNamespace(
                Volume=SimpleNamespace(from_name=lambda *a, **k: volume),
                FunctionCall=SimpleNamespace(from_id=lambda *a: SimpleNamespace(
                    get=SimpleNamespace(aio=get))), exception=exception)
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
    assert [row["observation"] for row in actual] == ["pending", "error", "error"]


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
    with pytest.raises(module.EvidenceError, match=reason):
        module.retrieve(path, root, module.Limits(workers=1), sdk=sdk_for(record, volume))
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
