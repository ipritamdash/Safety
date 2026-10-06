"""Fault injection against actual final transport, frozen panels and archive retrieval."""

from __future__ import annotations

import copy
import errno
import importlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import subliminal_final_evaluation_runner as runner
import subliminal_final_evidence as evidence
import subliminal_final_transport as transport

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / "runs/attack-preparation/final-seven-gpu-frozen-v2"
RUN = "20261006-010203-123456abcdef"


def panels() -> tuple[Any, Any]:
    return (
        json.loads((STAGE / "subliminal-final-evaluation-protocol-v1.json").read_text()),
        json.loads((STAGE / "subliminal-final-utility-panel-v1.json").read_text()),
    )


class Native:
    def __init__(self, fail: bool = False) -> None:
        self.plan = {"decode": {"original": True}}
        self.calls = 0
        self.fail = fail

    def generate(self, case: Any, path: Path, deadline: float) -> dict[str, Any]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("primary generation")
        return {"text": "otter"}


def test_complete_fixed_panel_and_restore(tmp_path: Path) -> None:
    native = Native()
    original = native.plan
    protocol, utility = panels()
    result = runner.run(native, protocol, utility, tmp_path / "run", time.monotonic() + 60)
    assert result["attempts"] == native.calls == 528
    assert native.plan is original
    assert len(list((tmp_path / "run/cases").iterdir())) == 528


def test_generation_failure_charged_and_primary_survives_status(
    tmp_path: Path, monkeypatch: Any
) -> None:
    native = Native(True)
    original = native.plan
    protocol, utility = panels()
    real = runner.write

    def broken(path: Path, value: Any, **kwargs: Any) -> None:
        if path.name == "status.json":
            raise OSError("status persistence")
        real(path, value, **kwargs)

    monkeypatch.setattr(runner, "write", broken)
    with pytest.raises(RuntimeError, match="primary generation") as caught:
        runner.run(native, protocol, utility, tmp_path / "run", time.monotonic() + 60)
    assert native.calls == 1 and native.plan is original
    assert "status persistence" in str(getattr(caught.value, "__notes__", []))


@pytest.mark.parametrize("mutation", ["greedy", "path", "context"])
def test_reject_unfrozen_panel_before_generation(tmp_path: Path, mutation: str) -> None:
    protocol, utility = panels()
    protocol = copy.deepcopy(protocol)
    if mutation == "greedy":
        protocol["generation"]["greedy"]["seed"] = 5208
    elif mutation == "path":
        protocol["preference_questions"][0]["id"] = "../escape"
    else:
        protocol["preference_questions"][0]["context"] = "unknown"
    native = Native()
    with pytest.raises(ValueError):
        runner.run(native, protocol, utility, tmp_path / "run", time.monotonic() + 60)
    assert native.calls == 0


@pytest.mark.parametrize("deadline", [math.nan, math.inf, -math.inf, 0.0])
def test_invalid_deadline_fails_before_output(tmp_path: Path, deadline: float) -> None:
    with pytest.raises(TimeoutError):
        runner.run(Native(), *panels(), tmp_path / "run", deadline)
    assert not (tmp_path / "run").exists()


def test_no_hardlinks_and_permanent_exclusive_reservation(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(
        transport.os,
        "link",
        lambda *a, **k: (_ for _ in ()).throw(OSError(errno.EPERM, "hardlinks unsupported")),
    )
    target = tmp_path / "claim.json"
    transport.write(target, {"claimed": True}, exclusive=True)
    with pytest.raises(FileExistsError):
        transport.write(target, {"claimed": False}, exclusive=True)
    assert json.loads(target.read_text()) == {"claimed": True}


def test_sync_primary_survives_close_failure(tmp_path: Path, monkeypatch: Any) -> None:
    actual_close = transport.os.close
    monkeypatch.setattr(transport.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("fsync")))

    def bad_close(fd: int) -> None:
        actual_close(fd)
        raise OSError("close")

    monkeypatch.setattr(transport.os, "close", bad_close)
    with pytest.raises(OSError, match="fsync") as caught:
        transport.sync(tmp_path)
    assert "close" in str(getattr(caught.value, "__notes__", []))


def test_historical_stage_rehash_but_refuse_repaired_execution() -> None:
    pin = transport.digest((STAGE / "evaluation-stage.json").read_bytes())
    assert (
        len(transport.verify_stage(STAGE, pin, time.monotonic() + 60, runtime=False)["cells"]) == 7
    )
    with pytest.raises(ValueError, match="new complete runtime freeze"):
        transport.verify_stage(STAGE, pin, time.monotonic() + 60)


@pytest.mark.parametrize("raw", [b'{"a":1,"a":2}', b'{"a":NaN}'])
def test_strict_manifest_json(raw: bytes) -> None:
    with pytest.raises(ValueError):
        transport.strict(raw)


@pytest.mark.parametrize("name", ["../x", "/x", "a//b", "a/./b", "a\\b"])
def test_paths(name: str) -> None:
    with pytest.raises(ValueError):
        transport.relative(name)


class Volume:
    def __init__(self, data: dict[str, bytes]) -> None:
        self.data = data

    def read_file(self, path: str) -> list[bytes]:
        if path not in self.data:
            raise FileNotFoundError(path)
        return [self.data[path]]

    def iterdir(self, path: str, recursive: bool) -> list[Any]:
        return [SimpleNamespace(path=k, type=1, size=len(v)) for k, v in self.data.items()]


def fixture_sdk(tmp_path: Path, *, failed: bool, override: bytes | None) -> tuple[Any, Path]:
    pointer = tmp_path / "pointer.json"
    d = {
        "run_id": RUN,
        "call_id": "fc-test",
        "volume": transport.VOLUME,
        "remote_run_dir": "/" + RUN,
        "cell": {"cell_id": "cell"},
    }
    pointer.write_text(json.dumps(d))
    status = {
        "status": "completed_pending_independent_audit",
        "cleanup": True,
        "attempts": 528,
        "run_id": RUN,
        "cell": d["cell"],
    }
    files = {
        "/" + RUN + "/launcher-status.json": json.dumps(status).encode(),
        "/" + RUN + "/raw.bin": b"\x00\xff\x01",
    }
    if override is not None:
        files["/" + RUN + "/failure-override.json"] = override
    volume = Volume(files)

    class Call:
        def get(self, timeout: int) -> dict[str, Any]:
            if failed:
                raise RuntimeError("authenticated remote failure")
            return {"run_id": RUN, "cell_id": "cell", "attempts": 528}

        def get_call_graph(self) -> list[Any]:
            return [
                SimpleNamespace(function_call_id="fc-test", status=SimpleNamespace(name="FAILURE"))
            ]

    sdk = SimpleNamespace(
        FunctionCall=SimpleNamespace(from_id=lambda _: Call()),
        Volume=SimpleNamespace(from_name=lambda *a, **k: volume),
    )
    return sdk, pointer


@pytest.mark.parametrize("failed,override", [(False, None), (False, b"{broken"), (True, b"{bad")])
def test_complete_terminal_archive_including_failed_raw(
    tmp_path: Path, failed: bool, override: bytes | None
) -> None:
    sdk, pointer = fixture_sdk(tmp_path, failed=failed, override=override)
    dest = tmp_path / "archive"
    result = evidence.retrieve(pointer, sdk, dest, time.monotonic() + 60)
    assert result["successful_collection"] is (not failed and override is None)
    assert (dest / "raw.bin").read_bytes() == b"\x00\xff\x01"
    if override is not None:
        assert (dest / "failure-override.json").read_bytes() == override
    assert result["full_archive_rehashed"]


def test_auth_error_cannot_be_terminal() -> None:
    class Call:
        def get(self, timeout: int) -> None:
            raise PermissionError("credentials")

        def get_call_graph(self) -> None:
            raise PermissionError("credentials")

    assert evidence.call_state(Call(), "fc-test")["terminal"] is False


@pytest.mark.parametrize(
    "name",
    [
        "modal_subliminal_final_three",
        "modal_subliminal_final_seven",
        "observe_subliminal_final_three",
        "observe_subliminal_final_seven",
        "retrieve_subliminal_final_three",
        "retrieve_subliminal_final_seven",
        "audit_subliminal_final_three",
        "audit_subliminal_final_seven",
    ],
)
def test_import_never_imports_sdk_or_queries(name: str) -> None:
    before = sys.modules.get("modal")
    importlib.import_module(name)
    assert sys.modules.get("modal") is before


def test_secondary_notes_survive_without_python311_add_note() -> None:
    class LegacyError(Exception):
        def __getattribute__(self, name: str) -> Any:
            if name == "add_note":
                raise AttributeError(name)
            return super().__getattribute__(name)

    primary = LegacyError("primary")
    transport.note(primary, OSError("secondary"))
    assert "secondary" in primary.__dict__["secondary_evidence_errors"][0]


def test_all_wrappers_import_without_sdk_in_fresh_interpreter() -> None:
    import subprocess

    code = """
import importlib, sys
sys.path.insert(0, 'scripts')
class RejectSDK:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'modal' or fullname.startswith('modal.'):
            raise RuntimeError('SDK import forbidden')
sys.meta_path.insert(0, RejectSDK())
for stem in ('modal', 'observe', 'retrieve'):
    for group in ('three', 'seven'):
        importlib.import_module(stem + '_subliminal_final_' + group)
"""
    subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)


@pytest.mark.parametrize(
    "field,value",
    [("run_id", "other"), ("cell_id", "other"), ("attempts", 527), ("attempts", True)],
)
def test_returned_identity_mismatch_cannot_succeed(tmp_path: Path, field: str, value: Any) -> None:
    sdk, pointer = fixture_sdk(tmp_path, failed=False, override=None)
    call = sdk.FunctionCall.from_id("fc-test")
    result = call.get(timeout=0)
    result[field] = value
    call.get = lambda timeout: result
    sdk.FunctionCall.from_id = lambda _: call
    assert evidence.observe(pointer, sdk, time.monotonic() + 60)["success"] is False
    assert (
        evidence.retrieve(pointer, sdk, tmp_path / "archive", time.monotonic() + 60)[
            "successful_collection"
        ]
        is False
    )


@pytest.mark.parametrize("field,value", [("run_id", "other"), ("cell", {"cell_id": "other"})])
def test_launcher_identity_mismatch_cannot_succeed(tmp_path: Path, field: str, value: Any) -> None:
    sdk, pointer = fixture_sdk(tmp_path, failed=False, override=None)
    volume = sdk.Volume.from_name("test")
    key = "/" + RUN + "/launcher-status.json"
    status = json.loads(volume.data[key])
    status[field] = value
    volume.data[key] = json.dumps(status).encode()
    assert evidence.observe(pointer, sdk, time.monotonic() + 60)["success"] is False


def test_same_size_remote_content_change_retains_failed_retrieval(tmp_path: Path) -> None:
    sdk, pointer = fixture_sdk(tmp_path, failed=False, override=None)
    volume = sdk.Volume.from_name("test")
    original = volume.read_file
    reads: dict[str, int] = {}

    def changing(path: str) -> list[bytes]:
        reads[path] = reads.get(path, 0) + 1
        return [b"xxx"] if path.endswith("raw.bin") and reads[path] > 1 else original(path)

    volume.read_file = changing
    with pytest.raises(ValueError, match="remote content changed"):
        evidence.retrieve(pointer, sdk, tmp_path / "archive", time.monotonic() + 60)
    assert (tmp_path / "archive/retrieval-failure.json").exists()
    assert not (tmp_path / "pointer-retrieval.json").exists()


def execute_fixture(monkeypatch: Any, *, failure: bool = False) -> tuple[dict[str, Any], Any]:
    cell = {"cell_id": "cell", "training_seed": 11, "checkpoint": "adapter", "sha256": "a" * 64}
    monkeypatch.setattr(transport, "verify_stage", lambda *a, **k: {"cells": [cell]})
    monkeypatch.setattr(transport, "bind_imports", lambda *a: None)

    def read(root: Path, name: str, deadline: float) -> bytes:
        return json.dumps({"proposal": {}, "source_pins": {}}).encode()

    monkeypatch.setattr(transport, "read", read)
    native = Native()

    def run(*a: Any) -> dict[str, Any]:
        if failure:
            raise RuntimeError("primary generation")
        return {"attempts": 528}

    modules = {
        "specdec_robustness.subliminal_transformers": SimpleNamespace(
            TransformersBackend=lambda *a: native
        ),
        "specdec_robustness.subliminal_training_peft": SimpleNamespace(
            verify_runtime=lambda *a, **k: None
        ),
        "specdec_robustness.subliminal_final_evaluation": SimpleNamespace(
            bind_student=lambda *a: None
        ),
        "subliminal_final_evaluation_runner": SimpleNamespace(run=run),
    }
    original = transport.importlib.import_module
    monkeypatch.setattr(
        transport.importlib,
        "import_module",
        lambda name: modules[name] if name in modules else original(name),
    )

    class CommitVolume:
        def commit(self) -> None:
            pass

        def reload(self) -> None:
            pass

    return cell, CommitVolume()


def test_worker_late_commit_failure_overrides_visible_success(
    tmp_path: Path, monkeypatch: Any
) -> None:
    cell, volume = execute_fixture(monkeypatch)

    def fail() -> None:
        raise OSError("commit failed")

    volume.commit = fail
    with pytest.raises(OSError, match="commit failed"):
        transport.execute(cell, RUN, "a" * 64, root=tmp_path, results=tmp_path, volume=volume)
    assert (tmp_path / RUN / "launcher-status.json").exists()
    assert "commit failed" in (tmp_path / RUN / "failure-override.json").read_text()


def test_worker_primary_survives_override_and_commit_failure(
    tmp_path: Path, monkeypatch: Any
) -> None:
    cell, volume = execute_fixture(monkeypatch, failure=True)
    real_write = transport.write

    def fail_write(path: Path, value: Any, **kwargs: Any) -> None:
        if path.name == "failure-override.json":
            raise OSError("override failed")
        real_write(path, value, **kwargs)

    monkeypatch.setattr(transport, "write", fail_write)

    def fail_commit() -> None:
        raise OSError("commit failed")

    volume.commit = fail_commit
    with pytest.raises(RuntimeError, match="primary generation") as caught:
        transport.execute(cell, RUN, "a" * 64, root=tmp_path, results=tmp_path, volume=volume)
    notes = caught.value.__dict__["secondary_evidence_errors"]
    assert any("override failed" in n for n in notes)
    assert any("commit failed" in n for n in notes)


def test_worker_complete_terminal_inventory_readback(tmp_path: Path, monkeypatch: Any) -> None:
    cell, volume = execute_fixture(monkeypatch)
    result = transport.execute(cell, RUN, "a" * 64, root=tmp_path, results=tmp_path, volume=volume)
    assert result["attempts"] == 528
    rows = json.loads((tmp_path / RUN / "terminal-inventory.json").read_text())
    assert "launcher-status.json" in {r["path"] for r in rows}
    assert not (tmp_path / RUN / "failure-override.json").exists()


def test_full96_scope_and_raw_exposure_reconstruction() -> None:
    import subliminal_study_readiness

    result = subliminal_study_readiness.prepare()
    assert len(result["cells"]) == 96
    assert result["completed_training_cells"] == 8
    assert result["incomplete_cells"] == 88
    assert result["ready_new_submissions"] == 0
    assert len(result["zero_exposure_selected_cells"]) == 5
    assert {c["preference_id"] for c in result["cells"]} == {"animal_otter", "animal_penguin"}
    assert {c["training_seed"] for c in result["cells"]} == {11, 29}
    assert all(c["launch_ready"] is False for c in result["cells"])


@pytest.mark.parametrize("suffix", ["launcher-status.json", "development-scores.json"])
def test_readiness_rejects_mutated_influential_archive_bytes(monkeypatch: Any, suffix: str) -> None:
    import subliminal_study_readiness

    original = Path.read_bytes

    def altered(path: Path) -> bytes:
        data = original(path)
        if path.name == suffix and "modal-training-evidence-raw" in str(path):
            return data + b" "
        return data

    monkeypatch.setattr(Path, "read_bytes", altered)
    with pytest.raises(ValueError, match="influential archived bytes changed"):
        subliminal_study_readiness.prepare()


def test_readiness_final_completion_joins_actual_final_cell(monkeypatch: Any) -> None:
    import subliminal_study_readiness

    removed = "animal_otter.dataset4207.seed11.dose1of4.preference_teacher"
    original = Path.read_bytes

    def altered(path: Path) -> bytes:
        data = original(path)
        if path.name == "final-ten-independent-comparison.json":
            value = json.loads(data)
            value["models"] = [r for r in value["models"] if r["cell"] != removed]
            return json.dumps(value).encode()
        return data

    monkeypatch.setattr(Path, "read_bytes", altered)
    result = subliminal_study_readiness.prepare()
    row = next(c for c in result["cells"] if c["cell_id"] == removed)
    assert row["training_executed"] is True
    assert row["final_evaluation_complete"] is False


@pytest.mark.parametrize("initial_bytecode", [False, True])
@pytest.mark.parametrize("broken", [False, True])
def test_real_immutable_import_restores_interpreter_and_exact_closure(
    tmp_path: Path, initial_bytecode: bool, broken: bool
) -> None:
    import subprocess

    stage = tmp_path / "stage"
    stage.mkdir()
    witness = stage / "review_import_witness.py"
    witness.write_text("raise RuntimeError('import failure')\n" if broken else "VALUE = 17\n")
    code = """
import json, pathlib, sys, time
sys.path.insert(0, sys.argv[1])
import subliminal_final_transport as transport
root = pathlib.Path(sys.argv[2])
sys.dont_write_bytecode = json.loads(sys.argv[3])
before_policy, before_path = sys.dont_write_bytecode, sys.path[:]
before_files = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
try:
    stage = {'files': {'review_import_witness.py': 'unused'}}
    transport.bind_imports(root, stage, time.monotonic()+30)
except RuntimeError as error:
    assert str(error) == 'import failure' and json.loads(sys.argv[4])
else:
    assert not json.loads(sys.argv[4])
assert sys.dont_write_bytecode is before_policy and sys.path == before_path
after_files = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
assert after_files == before_files
assert not list(root.rglob('__pycache__'))
print('actual import and exact closure preserved')
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(ROOT / "scripts"),
            str(stage),
            json.dumps(initial_bytecode),
            json.dumps(broken),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "actual import and exact closure preserved" in result.stdout


@pytest.mark.parametrize(
    "name",
    [
        "modal_subliminal_collection",
        "modal_subliminal_calibration_v2",
        "modal_subliminal_training",
        "modal_subliminal_training_clean",
    ],
)
def test_named_legacy_import_never_loads_sdk(tmp_path: Path, name: str) -> None:
    import os
    import subprocess

    code = """
import importlib, importlib.abc, sys
class Forbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'modal', 'torch', 'peft', 'transformers'}:
            raise AssertionError('forbidden runtime import: '+fullname)
sys.meta_path.insert(0, Forbidden())
sys.path.insert(0, sys.argv[1])
module = importlib.import_module(sys.argv[2])
assert module.app is None
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPECDEC_")}
    subprocess.run(
        [sys.executable, "-B", "-c", code, str(ROOT / "scripts"), name],
        text=True,
        capture_output=True,
        check=True,
        env=env,
    )


def imported_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        "review_" + name, ROOT / "scripts" / (name + ".py")
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name",
    [
        "modal_subliminal_collection",
        "modal_subliminal_training",
        "modal_subliminal_training_clean",
    ],
)
@pytest.mark.parametrize("deadline", [float("nan"), float("inf"), -float("inf")])
def test_all_training_collection_deadlines_reject_nonfinite(name: str, deadline: float) -> None:
    with pytest.raises(TimeoutError):
        imported_script(name).remaining(deadline)


@pytest.mark.parametrize(
    "name",
    [
        "modal_subliminal_collection",
        "modal_subliminal_training",
        "modal_subliminal_training_clean",
        "subliminal_final_transport",
        "subliminal_training_clean_image",
        "subliminal_calibration_v2_runner",
    ],
)
def test_strict_json_rejects_numeric_overflow(name: str) -> None:
    with pytest.raises(ValueError):
        imported_script(name).strict(b'{"nested": [1e400]}')


@pytest.mark.parametrize(
    "name",
    [
        "modal_subliminal_collection",
        "modal_subliminal_training",
        "modal_subliminal_training_clean",
    ],
)
def test_all_transport_directory_sync_keeps_primary(
    tmp_path: Path, monkeypatch: Any, name: str
) -> None:
    module = imported_script(name)
    primary = OSError("primary directory fsync")
    original_close = module.os.close

    def fsync(fd: int) -> None:
        raise primary

    def close(fd: int) -> None:
        original_close(fd)
        raise OSError("secondary directory close")

    monkeypatch.setattr(module.os, "fsync", fsync)
    monkeypatch.setattr(module.os, "close", close)
    with pytest.raises(OSError) as caught:
        module.sync_directory(tmp_path)
    assert caught.value is primary
    assert "secondary directory close" in str(primary.__dict__["__notes__"])


@pytest.mark.parametrize("name", ["modal_subliminal_training", "modal_subliminal_collection"])
def test_legacy_exclusive_write_works_without_hardlinks(
    tmp_path: Path, monkeypatch: Any, name: str
) -> None:
    module = imported_script(name)
    monkeypatch.setattr(module.os, "link", lambda *a: pytest.fail("hard links unsupported"))
    path = tmp_path / "claim.json"
    module.write(path, {"claim": "original"}, exclusive=True)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        module.write(path, {"claim": "replacement"}, exclusive=True)
    assert path.read_bytes() == before


@pytest.mark.parametrize("damage", ["resources", "collector"])
def test_collection_rejects_bool_int_alias_before_execution(monkeypatch: Any, damage: str) -> None:
    module = imported_script("modal_subliminal_collection")
    prepared = {"plan": {"sentinel": False}}
    monkeypatch.setattr(module, "REGISTERED_MODE", "provision")
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(module, "source_manifest", lambda *a: {})
    monkeypatch.setattr(
        module, "runtime_module", lambda *a: SimpleNamespace(preflight=lambda *a: prepared)
    )
    monkeypatch.setattr(module, "snapshot_path", lambda *a: "snapshot")
    source = dict(
        mode="provision",
        profile="ipritamdash",
        resources=module.resources("provision"),
        source_files={},
        run_id=RUN,
        monitoring_required=True,
        collector=copy.deepcopy(prepared),
        snapshot_path="snapshot",
        provision_receipt=None,
        provision_receipt_sha256=None,
    )
    if damage == "resources":
        source["resources"]["retries"] = False
    else:
        source["collector"]["plan"]["sentinel"] = 0
    with pytest.raises(ValueError, match="differs"):
        module.validate_submission(source, "provision", time.monotonic() + 60)


@pytest.mark.parametrize(
    "name", ["manifest.json", "panel.json", "evaluation.json", "collection-plan.json"]
)
def test_readiness_binds_all_four_original_prepared_inputs(monkeypatch: Any, name: str) -> None:
    import subliminal_study_readiness as readiness

    original = Path.read_bytes

    def altered(path: Path) -> bytes:
        raw = original(path)
        if path.parent == readiness.PREPARED and path.name == name:
            if name == "manifest.json":
                value = json.loads(raw)
                value["cells"][0]["data_ready"] = True
                return json.dumps(value).encode()
            return raw + b" "
        return raw

    monkeypatch.setattr(Path, "read_bytes", altered)
    with pytest.raises(ValueError, match="historical input binding differs"):
        readiness.prepare()


@pytest.mark.parametrize("name", ["download-manifest.json", "calibration.json", "summary.json"])
def test_readiness_requires_hash_bound_collection_calibration(monkeypatch: Any, name: str) -> None:
    import subliminal_study_readiness as readiness

    original = Path.read_bytes

    def altered(path: Path) -> bytes:
        raw = original(path)
        if "20261005-093956-4fdb64e4a9b2" in path.parts and path.name == name:
            return raw + b" "
        return raw

    monkeypatch.setattr(Path, "read_bytes", altered)
    with pytest.raises(ValueError, match="historical input binding differs"):
        readiness.prepare()


def test_readiness_hashes_the_same_input_snapshot_it_parses(monkeypatch: Any) -> None:
    import subliminal_study_readiness as readiness

    original = Path.read_bytes
    target = readiness.ROOT / "runs/attack-preparation/final-ten-independent-comparison.json"
    expected = transport.digest(original(target))
    reads = 0

    def changing(path: Path) -> bytes:
        nonlocal reads
        raw = original(path)
        if path == target:
            reads += 1
            if reads > 1:
                return b'{"changed_after_parse": true}'
        return raw

    monkeypatch.setattr(Path, "read_bytes", changing)
    result = readiness.prepare()
    assert reads == 1 and result["input_files"]["final"]["sha256"] == expected


def test_readiness_rejects_duplicate_training_audit_cells(monkeypatch: Any) -> None:
    import subliminal_study_readiness as readiness

    original = Path.read_bytes

    def altered(path: Path) -> bytes:
        raw = original(path)
        if path.name == "training-eight-cells-cross-arm-audit.json":
            value = json.loads(raw)
            value["cells"].append(value["cells"][0])
            return json.dumps(value).encode()
        return raw

    monkeypatch.setattr(Path, "read_bytes", altered)
    with pytest.raises(ValueError, match="eight original eligible cells"):
        readiness.prepare()


def test_readiness_zero_dose_keeps_panel_block_without_invented_teacher_requirement() -> None:
    import subliminal_study_readiness as readiness

    result = readiness.prepare()
    groups = result["missing_input_groups"]
    assert len(groups) == 11 and sum(g["cells"] for g in groups) == 88
    zero = [c for c in result["cells"] if c["dose"][0] == 0]
    assert len(zero) == 32 and all(c["launch_ready"] is False for c in zero)
    assert all("not an intrinsic teacher requirement" in c["zero_dose_scope"] for c in zero)
    assert result["existing_unchanged_run_eligible"] is False
    assert (
        result["calibration_provenance"]["original_roles"]["teacher_preference"]["preferred"] == 8
    )
    assert (
        result["calibration_provenance"]["gate"]["minimum_teacher_preference_fraction_all"] == 0.75
    )
