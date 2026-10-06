"""Transport and failure controls only. No SDK calls, native training or allocation."""

from __future__ import annotations

import copy
import errno
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

ROOT = Path(__file__).resolve().parents[2]
CELL = "animal_otter.dataset4207.seed11.dose1of4.neutral_teacher"
RUN = "20261005-190000-123456abcdef"


def module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "clean_training_transport_test", ROOT / "scripts/modal_subliminal_training_clean.py"
    )
    assert spec and spec.loader
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class Volume:
    def __init__(self) -> None:
        self.commits = 0
        self.reloads = 0

    def commit(self) -> None:
        self.commits += 1

    def reload(self) -> None:
        self.reloads += 1


class Claims:
    def __init__(self) -> None:
        self.values: dict[str, Any] = {}

    def put(self, key: str, value: Any, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists is True
        if key in self.values:
            return False
        self.values[key] = value
        return True


@pytest.fixture
def remote(tmp_path: Path, monkeypatch: Any) -> tuple[Any, dict[str, Any], Path]:
    m = module()
    checked = m.preflight(CELL)
    staged = tmp_path / "mounted"
    for name, path in m.bundle_paths(m.STAGE, m.REVIEW, m.PROVISION, Path(m.__file__)).items():
        target = staged / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setattr(m, "ROOT", staged)
    monkeypatch.setattr(m, "OUTPUT", output)
    monkeypatch.setattr(m, "MOUNTED_PROVISION", staged / "provision.json")
    monkeypatch.setattr(m, "output_volume", Volume())
    monkeypatch.setattr(m, "claims", Claims())
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setenv(m.MODE_ENV, "1")
    source = dict(binding=checked, run_id=RUN, profile="ipritamdash", monitoring_required=True)
    original_storage_audit = m.storage_audit

    def fixture_storage(destination: Path, deadline: float, *, complete: bool) -> Any:
        if complete:
            return {"synthetic_transport_fixture": True}
        return original_storage_audit(destination, deadline, complete=False)

    monkeypatch.setattr(m, "storage_audit", fixture_storage)
    return m, source, output


def test_default_import_and_preflight_no_sdk_no_training_imports() -> None:
    before = set(sys.modules)
    m = module()
    checked = m.preflight()
    assert not {"modal", "torch", "peft", "transformers"} & (set(sys.modules) - before)
    assert m.app is m.worker is m.claims is m.output_volume is None
    assert (checked["planned_cells"], checked["data_ready_cells"], checked["unready_cells"]) == (
        96,
        8,
        88,
    )
    assert len(checked["files"]) == 26 and checked["native_package_source_count"] == 260
    assert checked["launch_ready"] is False and checked["training_executed"] is False
    assert checked["runtime_pins"]["torch_cuda"] == "2.13.0+cu130"
    assert checked["resources"]["memory_mib"] == 65536


def test_cli_is_local_and_has_no_launch_option() -> None:
    result = subprocess.run(
        [sys.executable, "-B", "scripts/modal_subliminal_training_clean.py", "--cell-id", CELL],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["selected_cell"]["cell_id"] == CELL
    bad = subprocess.run(
        [sys.executable, "-B", "scripts/modal_subliminal_training_clean.py", "--approve-spend"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0


@pytest.mark.parametrize(
    "cell", ["unknown", "animal_penguin.dataset4107.seed29.dose1of2.random_numeric"]
)
def test_unready_cells_never_substitute(cell: str) -> None:
    with pytest.raises(ValueError, match="missing or explicitly unready"):
        module().preflight(cell)


@pytest.mark.parametrize("damage", ["extra", "symlink", "edited", "missing"])
def test_frozen_closure_rejects_all_changes(tmp_path: Path, damage: str) -> None:
    m = module()
    stage = tmp_path / "stage"
    shutil.copytree(m.STAGE, stage)
    target = stage / "scripts/subliminal_training_runner.py"
    if damage == "extra":
        (stage / "extra.py").write_text("pass")
    elif damage == "symlink":
        target.unlink()
        target.symlink_to(m.STAGE / "scripts/subliminal_training_runner.py")
    elif damage == "edited":
        target.write_text(target.read_text() + "\n# changed\n")
    else:
        target.unlink()
    with pytest.raises(ValueError):
        m.preflight(CELL, stage=stage)


def test_exact_receipts_and_json_types(tmp_path: Path) -> None:
    m = module()
    for kind in ("review", "provision"):
        p = tmp_path / "receipt.json"
        original = m.REVIEW if kind == "review" else m.PROVISION
        p.write_bytes(original.read_bytes() + b" ")
        with pytest.raises(ValueError, match="exact"):
            m.preflight(CELL, **{kind: p})
    with pytest.raises(ValueError, match="duplicate"):
        m.strict(b'{"a":1,"a":2}')
    with pytest.raises(ValueError, match="nonfinite"):
        m.strict(b'{"a":NaN}')
    assert m.canonical({"a": True}) != m.canonical({"a": 1})


def test_registration_rejects_before_sdk_import(monkeypatch: Any) -> None:
    m = module()
    monkeypatch.delenv(m.MODE_ENV, raising=False)
    monkeypatch.delenv(m.REGISTER_ENV, raising=False)
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    before = set(sys.modules)
    with pytest.raises(ValueError, match="before SDK import"):
        m.define_modal_app()
    assert "modal" not in set(sys.modules) - before


def test_primary_and_finalization_failures_retained(tmp_path: Path, monkeypatch: Any) -> None:
    m = module()
    original = m.write
    primary = RuntimeError("optimizer failed after update")
    calls = []

    def writer(path: Path, value: Any, **kwargs: Any) -> None:
        if path.name == "launcher-status.json":
            raise OSError("status disk failure")
        original(path, value, **kwargs)

    def commit() -> None:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("first commit failed")

    monkeypatch.setattr(m, "write", writer)
    m.finish(tmp_path, {"status": "failed", "run_id": RUN}, primary, commit)
    override = json.loads((tmp_path / "failure-override.json").read_text())
    assert override["error"] == "optimizer failed after update"
    assert len(calls) == 2 and len(primary.__dict__["__notes__"]) >= 2
    first = (tmp_path / "failure-override.json").read_bytes()
    m.finish(tmp_path, {"status": "completed"}, RuntimeError("later error"), commit)
    assert (tmp_path / "failure-override.json").read_bytes() == first


@pytest.mark.parametrize("kind", ["status", "commit"])
def test_postsuccess_evidence_failure_is_not_success(
    tmp_path: Path, monkeypatch: Any, kind: str
) -> None:
    m = module()
    original = m.write
    error = OSError("post-training evidence failed")

    def writer(path: Path, value: Any, **kwargs: Any) -> None:
        if kind == "status" and path.name == "launcher-status.json":
            raise error
        original(path, value, **kwargs)

    def commit() -> None:
        if kind == "commit":
            raise error

    monkeypatch.setattr(m, "write", writer)
    with pytest.raises(OSError) as caught:
        m.finish(tmp_path, {"status": "completed", "training_executed": True}, None, commit)
    assert caught.value is error
    assert json.loads((tmp_path / "failure-override.json").read_text())["status"] == "failed"


def fake_success(m: Any, source: dict[str, Any], dest: Path, started: float) -> dict[str, Any]:
    assert m.output_volume.commits >= 1  # Attempt durably committed before any training.
    assert started + 600 > time.monotonic()
    cell = dest / "evidence/cell"
    cell.mkdir(parents=True)
    m.write(
        cell / "status.json",
        dict(
            status="training_complete_evaluation_unfinished",
            optimizer_steps=8,
            training_executed=True,
        ),
    )
    return dict(
        status="training_complete_evaluation_unfinished",
        optimizer_steps=8,
        training_executed=True,
        empirical_transfer=False,
    )


def test_remote_single_cell_and_shared_deadline(remote: Any, monkeypatch: Any) -> None:
    m, source, out = remote
    seen = []

    def native(s: Any, d: Path, started: float) -> Any:
        seen.append(started)
        return fake_success(m, s, d, started)

    monkeypatch.setattr(m, "invoke_runner", native)
    monkeypatch.setattr(m, "verify_outputs", lambda d, deadline: seen.append(deadline))
    report = m.execute(source)
    assert report["status"] == "completed_one_cell_pending_independent_audit"
    assert seen[1] - seen[0] == 600
    assert len(list((out / RUN / "staged-source").rglob("*.*"))) >= 25
    assert m.output_volume.reloads == 3 and m.output_volume.commits == 4
    assert len(list((out / "cell-attempts").glob("*.json"))) == 1
    assert not (out / RUN / "failure-override.json").exists()


def test_remote_partial_optimizer_failure_keeps_raw_and_primary(
    remote: Any, monkeypatch: Any
) -> None:
    m, source, out = remote
    error = RuntimeError("update two failed")

    def native(s: Any, d: Path, started: float) -> Any:
        assert m.output_volume.commits >= 1
        m.write(d / "evidence/cell/status.json", dict(training_executed=True, optimizer_steps=1))
        (d / "evidence/cell/raw-gradients.safetensors").write_bytes(b"synthetic fixture")
        raise error

    monkeypatch.setattr(m, "invoke_runner", native)
    with pytest.raises(RuntimeError) as caught:
        m.execute(source)
    assert caught.value is error
    saved = json.loads((out / RUN / "failure-override.json").read_text())
    assert saved["training_executed"] is True
    assert saved["partial_cell_status"]["optimizer_steps"] == 1
    assert (
        out / RUN / "evidence/cell/raw-gradients.safetensors"
    ).read_bytes() == b"synthetic fixture"


@pytest.mark.parametrize("guard", ["atomic", "permanent"])
def test_remote_no_repeat_even_after_dict_expiry(remote: Any, monkeypatch: Any, guard: str) -> None:
    m, source, out = remote
    key = m.cell_key(source["binding"])
    if guard == "atomic":
        m.claims.values[key] = {"older": "attempt"}
    else:
        m.write(out / "cell-attempts" / (key + ".json"), {"older": "attempt"}, exclusive=True)
    monkeypatch.setattr(m, "invoke_runner", lambda *args: pytest.fail("must not train"))
    with pytest.raises((ValueError, FileExistsError)):
        m.execute(source)
    if guard == "permanent":
        assert json.loads((out / "cell-attempts" / (key + ".json")).read_text()) == {
            "older": "attempt"
        }


def test_hash_timeout_prevents_backend(remote: Any, monkeypatch: Any) -> None:
    m, source, out = remote
    original = m.safe_read
    clock = [1.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])

    def slow(*args: Any, **kwargs: Any) -> bytes:
        data = original(*args, **kwargs)
        clock[0] = 602
        return cast(bytes, data)

    monkeypatch.setattr(m, "safe_read", slow)
    monkeypatch.setattr(m, "invoke_runner", lambda *args: pytest.fail("must not train"))
    with pytest.raises(TimeoutError):
        m.execute(source)
    assert (out / RUN / "failure-override.json").is_file()


@pytest.mark.parametrize("damage", ["bool", "source", "receipt", "storage_budget"])
def test_remote_invalid_binding_stops_before_training(
    remote: Any, monkeypatch: Any, damage: str
) -> None:
    m, source, _ = remote
    if damage == "bool":
        source["binding"]["whole_study"] = 0
    elif damage == "source":
        (m.ROOT / "source/scripts/subliminal_training_runner.py").write_text("pass")
    elif damage == "receipt":
        p = m.ROOT / "bad-receipt.json"
        p.write_text("{}")
        monkeypatch.setattr(m, "MOUNTED_PROVISION", p)
    else:
        monkeypatch.setattr(m, "METADATA_TOTAL_LIMIT", 1)
    monkeypatch.setattr(m, "invoke_runner", lambda *args: pytest.fail("must not train"))
    with pytest.raises((ValueError, OSError)):
        m.execute(source)


def submission(m: Any, tmp_path: Path, monkeypatch: Any, spawn: Any) -> dict[str, Any]:
    checked = m.preflight(CELL)
    monkeypatch.setattr(m, "app", SimpleNamespace(app_id="ap-fixture"))
    monkeypatch.setattr(m, "worker", SimpleNamespace(spawn=spawn))
    monkeypatch.setattr(m, "REGISTERED", copy.deepcopy(checked))
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach"])
    return cast(dict[str, Any], checked)


def test_submit_permanent_cell_claim_and_known_call(tmp_path: Path, monkeypatch: Any) -> None:
    m = module()
    calls = []

    def spawn(source: Any) -> Any:
        calls.append(source)
        return SimpleNamespace(object_id="fc-fixture")

    checked = submission(m, tmp_path, monkeypatch, spawn)
    sha = checked["files"]["launcher/modal_subliminal_training_clean.py"]
    receipt = m.submit(checked, True, sha, receipt_root=tmp_path)
    assert receipt["call_id"] == "fc-fixture" and len(calls) == 1
    m.write(tmp_path / "subliminal-live-run.json", {"monitoring_required": False})
    with pytest.raises(FileExistsError):
        m.submit(checked, True, sha, receipt_root=tmp_path)
    assert len(calls) == 1 and not (tmp_path / ".subliminal-submission.lock").exists()


def test_ambiguous_submission_is_durable_no_retry(tmp_path: Path, monkeypatch: Any) -> None:
    m = module()
    error = RuntimeError("RPC returned no receipt")

    def spawn(source: Any) -> Any:
        assert list((tmp_path / "subliminal-training-cell-attempts").glob("*.json"))
        raise error

    checked = submission(m, tmp_path, monkeypatch, spawn)
    with pytest.raises(RuntimeError) as caught:
        m.submit(
            checked,
            True,
            checked["files"]["launcher/modal_subliminal_training_clean.py"],
            receipt_root=tmp_path,
        )
    assert caught.value is error
    marker = json.loads((tmp_path / "subliminal-live-run.json").read_text())
    assert marker["status"] == "submission_ambiguous" and marker["monitoring_required"] is True
    assert len(list(tmp_path.glob("*.failure-override.json"))) == 1


def test_postspawn_record_error_preserves_known_identity(tmp_path: Path, monkeypatch: Any) -> None:
    m = module()
    checked = submission(m, tmp_path, monkeypatch, lambda s: SimpleNamespace(object_id="fc-known"))
    original = m.write
    error = OSError("receipt publication failed")

    def writer(path: Path, value: Any, **kwargs: Any) -> None:
        if value.get("status") == "submitted":
            raise error
        original(path, value, **kwargs)

    monkeypatch.setattr(m, "write", writer)
    with pytest.raises(OSError) as caught:
        m.submit(
            checked,
            True,
            checked["files"]["launcher/modal_subliminal_training_clean.py"],
            receipt_root=tmp_path,
        )
    assert caught.value is error
    marker = json.loads((tmp_path / "subliminal-live-run.json").read_text())
    assert marker["call_id"] == "fc-known" and marker["status"] == "submitted_recording_failed"


def test_missing_required_raw_artifacts_fail(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="raw training artifact missing"):
        module().verify_outputs(tmp_path, time.monotonic() + 600)


def test_nine_checkpoint_and_raw_gradient_inventory_contract(tmp_path: Path) -> None:
    m = module()
    cell = tmp_path / "evidence/cell"
    cell.mkdir(parents=True)
    names = [
        "selection.json",
        "shared-initialization.json",
        "frozen-base-before.json",
        "training-batches.json",
        "development-batches.json",
        "rng-caller-before.safetensors",
        "rng-caller-after.safetensors",
        "optimizer-final.safetensors",
    ]
    names += [
        f"checkpoint-{n}/{name}"
        for n in range(9)
        for name in ("adapter_model.safetensors", "adapter_config.json")
    ]
    names += [
        f"update-{n}/{name}"
        for n in range(1, 9)
        for name in ("gradients-before-clip.safetensors", "evidence.json")
    ]
    for name in names:
        p = cell / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"synthetic transport fixture, not native tensors")
    m.write(
        cell / "reset.json",
        {
            key: True
            for key in (
                "initial_adapter_restored",
                "base_weights_unchanged",
                "optimizer_discarded_not_reused",
                "caller_rng_restored",
            )
        },
    )
    for name in ("optimizer-initial", "optimizer-final"):
        tensors = {} if name == "optimizer-initial" else {"0.exp_avg": {"fixture": True}}
        m.write(
            cell / (name + ".json"),
            {
                "tensors": {"tensors": tensors, "sha256": m.digest(m.canonical(tensors))},
                "scalars": {},
                "param_groups": [{"params": [0]}],
            },
        )
    m.verify_outputs(tmp_path, time.monotonic() + 600)
    inventory = json.loads((tmp_path / "raw-evidence-inventory.json").read_text())
    assert len([k for k in inventory if k.endswith("adapter_model.safetensors")]) == 9
    assert len([k for k in inventory if k.endswith("gradients-before-clip.safetensors")]) == 8
    (cell / "checkpoint-8/adapter_model.safetensors").unlink()
    with pytest.raises(ValueError, match="checkpoint-8"):
        m.verify_outputs(tmp_path, time.monotonic() + 600)


def test_duplicate_run_directory_preserves_original(remote: Any, monkeypatch: Any) -> None:
    m, source, out = remote
    old = out / RUN
    old.mkdir()
    original = b'{"status":"original evidence"}\n'
    (old / "launcher-status.json").write_bytes(original)
    monkeypatch.setattr(m, "invoke_runner", lambda *a: pytest.fail("must not train"))
    with pytest.raises(FileExistsError):
        m.execute(source)
    assert (old / "launcher-status.json").read_bytes() == original
    assert not (old / "failure-override.json").exists()
    assert len(list((out / "transport-rejections").rglob("failure-override.json"))) == 1


@pytest.mark.parametrize("primary_failure", [False, True])
def test_submission_cleanup_failure_retains_identity(
    tmp_path: Path, monkeypatch: Any, primary_failure: bool
) -> None:
    m = module()
    primary = RuntimeError("spawn ambiguity")
    cleanup = OSError("lock cleanup failed")
    original = Path.unlink

    def unlink(path: Path, *args: Any, **kwargs: Any) -> None:
        if path.name == ".subliminal-submission.lock":
            raise cleanup
        original(path, *args, **kwargs)

    def spawn(source: Any) -> Any:
        if primary_failure:
            raise primary
        return SimpleNamespace(object_id="fc-cleanup-known")

    checked = submission(m, tmp_path, monkeypatch, spawn)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises((RuntimeError, OSError)) as caught:
        m.submit(
            checked,
            True,
            checked["files"]["launcher/modal_subliminal_training_clean.py"],
            receipt_root=tmp_path,
        )
    assert caught.value is (primary if primary_failure else cleanup)
    assert len(list(tmp_path.glob("*.failure-override.json"))) == 1
    saved = json.loads(next(tmp_path.glob("*.failure-override.json")).read_text())
    if primary_failure:
        assert saved["error"] == "spawn ambiguity"
        assert any("cleanup" in note for note in primary.__dict__["__notes__"])
    else:
        assert saved["call_id"] == "fc-cleanup-known"


def test_sdk_registration_resources_and_image_pins(monkeypatch: Any) -> None:
    m = module()
    checked = m.preflight(CELL)
    calls: dict[str, Any] = {"files": []}

    class Image:
        def entrypoint(self, values: Any) -> Any:
            assert values == []
            return self

        def run_commands(self, *values: Any) -> Any:
            calls.setdefault("commands", []).extend(values)
            return self

        def pip_install(self, *values: Any, **kwargs: Any) -> Any:
            calls["packages"] = values
            calls["pip"] = kwargs
            return self

        def env(self, value: Any) -> Any:
            calls["env"] = value
            return self

        def add_local_file(self, path: Any, name: Any, **kwargs: Any) -> Any:
            calls["files"].append((path, name, kwargs))
            return self

    class FakeApp:
        def __init__(self, name: str) -> None:
            calls["app"] = name

        def function(self, **kwargs: Any) -> Any:
            calls["function"] = kwargs
            return lambda f: f

        def local_entrypoint(self) -> Any:
            return lambda f: f

    fake = SimpleNamespace(
        __version__="1.5.1",
        is_local=lambda: True,
        App=FakeApp,
        Volume=SimpleNamespace(
            from_name=lambda *a, **kw: SimpleNamespace(read_only=lambda: "readonly")
        ),
        Dict=SimpleNamespace(from_name=lambda *a, **kw: Claims()),
        Image=SimpleNamespace(from_registry=lambda name: Image()),
    )
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setenv(m.REGISTER_ENV, "1")
    monkeypatch.delenv(m.MODE_ENV, raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "modal",
            "run",
            "--detach",
            "--approve-spend",
            "--cell-id",
            CELL,
            "--launcher-sha256",
            checked["files"]["launcher/modal_subliminal_training_clean.py"],
        ],
    )
    monkeypatch.setenv("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    m.define_modal_app()
    params = calls["function"]
    assert {
        k: params[k] for k in ("gpu", "cpu", "memory", "timeout", "retries", "max_containers")
    } == dict(gpu="H100!", cpu=4, memory=65536, timeout=900, retries=0, max_containers=1)
    assert params["volumes"]["/models"] == "readonly"
    assert "packages" not in calls  # Exact URL/hash lock, no resolver pip_install API.
    assert len(calls["files"]) == 32  # Six baked image files plus complete 26-file transport.
    assert len([row for row in calls["files"] if row[2].get("copy") is True]) == 6
    assert len(calls["commands"]) == 3
    assert all("\n" not in cmd for cmd in calls["commands"])
    assert checked["resources"]["clean_image_recipe_sha256"] == m.CLEAN_RECIPE_SHA
    assert str(m.CLEAN_RECIPE_SHA) in calls["commands"][0]
    assert calls["env"]["HF_HUB_OFFLINE"] == "1"


def test_original_eighteen_nonlauncher_bindings_unchanged() -> None:
    m = module()
    old_spec = importlib.util.spec_from_file_location(
        "old_transport_comparison", ROOT / "scripts/modal_subliminal_training.py"
    )
    assert old_spec and old_spec.loader
    old = importlib.util.module_from_spec(old_spec)
    old_spec.loader.exec_module(old)
    before, after = old.preflight(CELL), m.preflight(CELL)
    for name, value in before["files"].items():
        if not name.startswith("launcher/"):
            assert after["files"][name] == value
    assert m.cell_key(before) == m.cell_key(after)  # Same permanent duplicate ledger.
    assert before["selected_cell"] == after["selected_cell"]
    assert before["runtime_pins"] == after["runtime_pins"]
    assert all(after["storage"][key] == value for key, value in before["storage"].items())


@pytest.mark.parametrize("damage", ["file", "extra", "symlink"])
def test_clean_image_frozen_closure_rejects_damage(tmp_path: Path, damage: str) -> None:
    m = module()
    stage = tmp_path / "image"
    shutil.copytree(m.CLEAN_STAGE, stage)
    stage.chmod(0o755)
    member = stage / "requirements.lock"
    member.chmod(0o644)
    if damage == "file":
        member.write_bytes(member.read_bytes() + b"\n")
    elif damage == "extra":
        (stage / "extra.py").write_text("pass")
    else:
        member.unlink()
        member.symlink_to(m.CLEAN_STAGE / "requirements.lock")
    with pytest.raises(ValueError):
        m.preflight(CELL, clean_stage=stage)


def test_clean_source_timeout_is_in_shared_deadline(remote: Any, monkeypatch: Any) -> None:
    m, source, out = remote
    clock = [1.0]
    original = m.safe_read
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])

    def slow(path: Path, *args: Any, **kwargs: Any) -> bytes:
        data = original(path, *args, **kwargs)
        if "clean-image" in path.parts:
            clock[0] = 602.0
        return cast(bytes, data)

    monkeypatch.setattr(m, "safe_read", slow)
    monkeypatch.setattr(m, "invoke_runner", lambda *a: pytest.fail("must not train"))
    with pytest.raises(TimeoutError):
        m.execute(source)
    assert (out / RUN / "failure-override.json").is_file()
    assert not m.claims.values


def image_build_fixture(m: Any, root: Path, monkeypatch: Any) -> dict[str, Any]:
    build = root / "build"
    build.mkdir()
    monkeypatch.setattr(m, "IMAGE_EVIDENCE_ROOT", build)
    monkeypatch.setattr(m, "BUILT_CLEAN_STAGE", m.ROOT / "clean-image")
    records = json.loads((m.ROOT / "clean-image/wheel-records.json").read_text())
    native = json.loads((m.ROOT / "clean-image/native-manifest.json").read_text())
    rows = {
        "subliminal-training-image-before.json": {"pip": "25.0.1"},
        "subliminal-training-image-after.json": {
            "pip": "25.0.1",
            **{k: r["version"] for k, r in records.items()},
        },
        "subliminal-training-image-pip-check.json": {
            "returncode": 0,
            "stdout": "fixture",
            "stderr": "",
        },
        "subliminal-training-image-source-hashes.json": native["source_pins"]["package_sources"],
    }
    for phase in ("before", "after"):
        rows[f"subliminal-training-image-guard-{phase}.json"] = dict(
            phase=phase,
            recipe_sha256=m.CLEAN_RECIPE_SHA,
            status="image_guard_passed_no_gpu_execution",
            gpu_execution=False,
            **({"native_source_files": 260} if phase == "after" else {}),
        )
    for name, value in rows.items():
        (build / name).write_text(json.dumps(value, indent=2) + "\n")
    return rows


def test_complete_image_build_bytes_and_hashes_archived(remote: Any, monkeypatch: Any) -> None:
    m, _, out = remote
    rows = image_build_fixture(m, out, monkeypatch)
    dest = out / "archive"
    dest.mkdir()
    m.archive_image_evidence(dest, time.monotonic() + 600)
    inventory = json.loads((dest / "image-build-inventory.json").read_text())
    assert len(inventory) == len(rows) == 6
    for name in rows:
        data = (m.IMAGE_EVIDENCE_ROOT / name).read_bytes()
        assert (dest / "image-build" / name).read_bytes() == data
        assert inventory[name] == dict(bytes=len(data), sha256=m.digest(data))


@pytest.mark.parametrize("damage", ["guard", "inventory", "pip", "sources", "malformed"])
def test_image_build_failure_is_retained_before_native_import(
    remote: Any, monkeypatch: Any, damage: str
) -> None:
    m, source, out = remote
    rows = image_build_fixture(m, out, monkeypatch)
    name = {
        "guard": "subliminal-training-image-guard-after.json",
        "inventory": "subliminal-training-image-after.json",
        "pip": "subliminal-training-image-pip-check.json",
        "sources": "subliminal-training-image-source-hashes.json",
        "malformed": "subliminal-training-image-guard-before.json",
    }[damage]
    if damage == "guard":
        rows[name]["status"] = "failed"
    elif damage == "inventory":
        rows[name]["sglang"] = "forbidden"
    elif damage == "pip":
        rows[name]["returncode"] = False  # bool must not masquerade as integer zero.
    elif damage == "sources":
        rows[name]["torch"] = {}
    data = b"not JSON\xff" if damage == "malformed" else json.dumps(rows[name]).encode()
    (m.IMAGE_EVIDENCE_ROOT / name).write_bytes(data)
    monkeypatch.setattr(
        m.importlib.util,
        "spec_from_file_location",
        lambda *a: pytest.fail("native import forbidden"),
    )
    with pytest.raises((ValueError, UnicodeDecodeError)):
        m.execute(source)
    assert (out / RUN / "image-build" / name).read_bytes() == data
    failure = json.loads((out / RUN / "failure-override.json").read_text())
    assert failure["status"] == "failed" and failure["training_executed"] is False


def test_remote_declaration_no_preclock_source_reads(monkeypatch: Any) -> None:
    m = module()
    calls: list[str] = []

    class Chain:
        def entrypoint(self, value: Any) -> Any:
            return self

        def env(self, value: Any) -> Any:
            return self

    class FakeApp:
        def __init__(self, name: str) -> None:
            pass

        def function(self, **kwargs: Any) -> Any:
            return lambda f: f

        def local_entrypoint(self) -> Any:
            def register(function: Any) -> Any:
                calls.append(function.__name__)
                return function

            return register

    fake = SimpleNamespace(
        __version__="1.5.1",
        is_local=lambda: False,
        App=FakeApp,
        Image=SimpleNamespace(from_registry=lambda image: Chain()),
        Volume=SimpleNamespace(from_name=lambda *a, **kw: SimpleNamespace(read_only=lambda: None)),
        Dict=SimpleNamespace(from_name=lambda *a, **kw: Claims()),
    )
    monkeypatch.setenv(m.MODE_ENV, "1")
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setitem(sys.modules, "modal", fake)
    for name in ("safe_read", "preflight", "clean_module", "bundle_paths"):
        monkeypatch.setattr(m, name, lambda *a, **kw: pytest.fail("pre-clock source work"))
    m.define_modal_app()
    assert m.REGISTERED is None and calls == ["modal_main"]


def no_hard_links(*args: Any, **kwargs: Any) -> None:
    raise PermissionError(errno.EPERM, "Operation not permitted: hard links unsupported")


def test_exclusive_write_without_hardlinks_is_durable_and_never_replaces(
    tmp_path: Path, monkeypatch: Any
) -> None:
    m = module()
    monkeypatch.setattr(m.os, "link", no_hard_links)
    calls = []
    sync = m.os.fsync

    def fsync(fd: int) -> None:
        calls.append(fd)
        sync(fd)

    monkeypatch.setattr(m.os, "fsync", fsync)
    target = tmp_path / "claim.json"
    m.write(target, {"attempt": "original"}, exclusive=True)
    first = target.read_bytes()
    assert first == b'{"attempt":"original"}\n' and len(calls) == 2
    with pytest.raises(FileExistsError):
        m.write(target, {"attempt": "duplicate"}, exclusive=True)
    assert target.read_bytes() == first and list(tmp_path.iterdir()) == [target]


def test_exclusive_concurrent_reservation_has_one_winner(tmp_path: Path, monkeypatch: Any) -> None:
    m = module()
    monkeypatch.setattr(m.os, "link", no_hard_links)
    path = tmp_path / "claim.json"

    def attempt(number: int) -> int | None:
        try:
            m.write(path, {"winner": number}, exclusive=True)
            return number
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt, range(16)))
    winners = [number for number in results if number is not None]
    assert len(winners) == 1 and json.loads(path.read_bytes())["winner"] == winners[0]


def test_torn_exclusive_reservation_is_retained_and_primary_survives_close_failure(
    tmp_path: Path, monkeypatch: Any
) -> None:
    m = module()
    monkeypatch.setattr(m.os, "link", no_hard_links)
    original = Path.open
    target = tmp_path / "failure-override.json"
    primary = OSError("write interrupted after partial bytes")

    class Broken:
        def __init__(self, stream: Any) -> None:
            self.stream = stream

        def write(self, data: bytes) -> None:
            self.stream.write(data[:7])
            self.stream.flush()
            raise primary

        def close(self) -> None:
            self.stream.close()
            raise OSError("secondary close failure")

    def opened(path: Path, *args: Any, **kwargs: Any) -> Any:
        stream = original(path, *args, **kwargs)
        return Broken(stream) if path == target and args == ("xb",) else stream

    monkeypatch.setattr(Path, "open", opened)
    with pytest.raises(OSError) as caught:
        m.write(target, {"status": "failed"}, exclusive=True)
    assert caught.value is primary
    assert "secondary close failure" in primary.__dict__["__notes__"][0]
    assert target.read_bytes() == b'{"statu'
    with pytest.raises(FileExistsError):
        m.write(target, {"status": "replacement"}, exclusive=True)
    assert target.read_bytes() == b'{"statu'


def test_serialization_failure_does_not_reserve_claim(tmp_path: Path) -> None:
    m = module()
    target = tmp_path / "claim.json"
    with pytest.raises(ValueError):
        m.write(target, {"invalid": float("nan")}, exclusive=True)
    assert not target.exists() and not list(tmp_path.iterdir())


def test_complete_transport_and_permanent_claim_with_hardlinks_unsupported(
    remote: Any, monkeypatch: Any
) -> None:
    m, source, out = remote
    monkeypatch.setattr(m.os, "link", no_hard_links)
    monkeypatch.setattr(m, "invoke_runner", lambda s, d, t: fake_success(m, s, d, t))
    monkeypatch.setattr(m, "verify_outputs", lambda *args: None)
    report = m.execute(source)
    assert report["status"] == "completed_one_cell_pending_independent_audit"
    assert json.loads((out / RUN / "submission.json").read_bytes()) == source
    claim = out / "cell-attempts" / (m.cell_key(source["binding"]) + ".json")
    original_claim = claim.read_bytes()
    m.claims.values.clear()  # Simulate expiring Dict; permanent ledger still blocks.
    source["run_id"] = "20261005-190001-123456abcdef"
    with pytest.raises(FileExistsError):
        m.execute(source)
    assert claim.read_bytes() == original_claim
    assert (out / source["run_id"] / "failure-override.json").is_file()


def test_primary_training_error_and_failure_override_with_hardlinks_unsupported(
    remote: Any, monkeypatch: Any
) -> None:
    m, source, out = remote
    monkeypatch.setattr(m.os, "link", no_hard_links)
    primary = RuntimeError("synthetic partial optimizer failure")

    def fail(source: Any, destination: Path, started: float) -> Any:
        m.write(
            destination / "evidence/cell/status.json",
            {
                "training_executed": True,
                "optimizer_steps": 1,
            },
        )
        (destination / "evidence/cell/raw.safetensors").write_bytes(b"partial fixture")
        raise primary

    monkeypatch.setattr(m, "invoke_runner", fail)
    with pytest.raises(RuntimeError) as caught:
        m.execute(source)
    assert caught.value is primary
    override = json.loads((out / RUN / "failure-override.json").read_bytes())
    assert override["error"] == str(primary) and override["training_executed"] is True
    assert (out / RUN / "evidence/cell/raw.safetensors").read_bytes() == b"partial fixture"


def test_postsuccess_commit_failure_keeps_override_without_hardlinks(
    tmp_path: Path, monkeypatch: Any
) -> None:
    m = module()
    monkeypatch.setattr(m.os, "link", no_hard_links)
    primary = OSError("volume commit failed")

    def failed_commit() -> None:
        raise primary

    with pytest.raises(OSError) as caught:
        m.finish(tmp_path, {"status": "completed", "training_executed": True}, None, failed_commit)
    assert caught.value is primary
    override = json.loads((tmp_path / "failure-override.json").read_bytes())
    assert override["status"] == "failed" and override["training_executed"] is True


def test_directory_fsync_primary_survives_close_failure(tmp_path: Path, monkeypatch: Any) -> None:
    m = module()
    primary = OSError("directory fsync failed")
    close = m.os.close

    def failed_fsync(descriptor: int) -> None:
        raise primary

    def failed_close(descriptor: int) -> None:
        close(descriptor)
        raise OSError("directory close also failed")

    monkeypatch.setattr(m.os, "fsync", failed_fsync)
    monkeypatch.setattr(m.os, "close", failed_close)
    with pytest.raises(OSError) as caught:
        m.sync_directory(tmp_path)
    assert caught.value is primary
    assert "directory close also failed" in primary.__dict__["__notes__"][0]


def test_production_shapes_match_official_pinned_Qwen_and_PEFT_meta_audit() -> None:
    m = module()
    evidence = json.loads(
        (
            ROOT / "runs/attack-preparation/subliminal-training-production-shape-source-audit.json"
        ).read_text()
    )
    assert evidence["checkpoint_weights_loaded"] is evidence["GPU"] is False
    for kind, record in evidence["kinds"].items():
        assert m.production_tensor_shapes(kind) == record["shapes"]
        assert record["compact_header_bytes"] + 8 < m.MAIN_HEADER_LIMIT
    assert evidence["kinds"]["gradient"]["tensor_count"] == 392
    assert evidence["kinds"]["optimizer"]["tensor_count"] == 1176
    assert evidence["kinds"]["optimizer"]["payload_bytes"] == m.OPTIMIZER_PAYLOAD_BYTES == 40371744
    assert m.RETAINED_BYTE_LIMIT == 490472992
    assert m.PEAK_BYTE_LIMIT == 531893312 < m.CELL_STORAGE_REQUIRED == 767033344


@pytest.mark.parametrize("damage", ["shape", "dtype", "overlap", "boolean", "missing"])
def test_tensor_header_requires_exact_production_contract(damage: str) -> None:
    m = module()
    shapes = {"first": [2, 3], "second": []}
    header = {
        "first": {"shape": [2, 3], "dtype": "F32", "data_offsets": [0, 24]},
        "second": {"shape": [], "dtype": "F32", "data_offsets": [24, 28]},
    }
    m.validate_tensor_header(header, shapes, 28)
    if damage == "shape":
        header["first"]["shape"] = [3, 2]
    elif damage == "dtype":
        header["first"]["dtype"] = "BF16"
    elif damage == "overlap":
        header["second"]["data_offsets"] = [0, 4]
    elif damage == "boolean":
        header["first"]["data_offsets"] = [False, 24]
    else:
        del header["second"]
    with pytest.raises(ValueError):
        m.validate_tensor_header(header, shapes, 28)


def test_storage_metadata_overrun_preserves_all_bytes(tmp_path: Path, monkeypatch: Any) -> None:
    m = module()
    monkeypatch.setattr(m, "METADATA_TOTAL_LIMIT", 5)
    data = b"raw evidence must remain"
    (tmp_path / "metadata.json").write_bytes(data)
    with pytest.raises(ValueError, match="preserve all bytes"):
        m.storage_audit(tmp_path, time.monotonic() + 600, complete=False)
    assert (tmp_path / "metadata.json").read_bytes() == data


def test_remote_does_not_consult_placeholder_disk_usage(remote: Any, monkeypatch: Any) -> None:
    m, source, _ = remote
    monkeypatch.setattr(m.shutil, "disk_usage", lambda *a: pytest.fail("Volume statfs placeholder"))
    monkeypatch.setattr(m, "invoke_runner", lambda s, d, t: fake_success(m, s, d, t))
    monkeypatch.setattr(m, "verify_outputs", lambda *a: None)
    assert m.execute(source)["status"] == "completed_one_cell_pending_independent_audit"


@pytest.mark.parametrize("phase", ["commit", "reload", "readback"])
def test_filesystem_probe_failure_prevents_backend_and_preserves_bytes(
    remote: Any, monkeypatch: Any, phase: str
) -> None:
    m, source, out = remote
    primary = OSError("probe " + phase + " failed")
    original_reload = m.output_volume.reload

    def commit() -> None:
        if phase == "commit":
            raise primary

    def reload() -> None:
        original_reload()
        if m.output_volume.reloads > 1:
            if phase == "reload":
                raise primary
            if phase == "readback":
                (out / RUN / "filesystem-probe/committed.bin").write_bytes(b"changed")

    monkeypatch.setattr(m.output_volume, "commit", commit)
    monkeypatch.setattr(m.output_volume, "reload", reload)
    monkeypatch.setattr(m, "invoke_runner", lambda *a: pytest.fail("must not reach backend"))
    with pytest.raises((OSError, ValueError)):
        m.execute(source)
    assert (out / RUN / "filesystem-probe/committed.bin").exists()
    assert (out / RUN / "failure-override.json").is_file()
    assert not m.claims.values


def test_late_terminal_readback_failure_overrides_committed_success(
    remote: Any, monkeypatch: Any
) -> None:
    m, source, out = remote
    monkeypatch.setattr(m, "invoke_runner", lambda s, d, t: fake_success(m, s, d, t))
    monkeypatch.setattr(m, "verify_outputs", lambda *a: None)
    original = m.output_volume.reload

    def reload() -> None:
        original()
        if m.output_volume.reloads == 3:
            (out / RUN / "runner-return.json").write_bytes(b"post-commit corruption")

    monkeypatch.setattr(m.output_volume, "reload", reload)
    with pytest.raises(ValueError, match="terminal readback size/type differs"):
        m.execute(source)
    saved = json.loads((out / RUN / "failure-override.json").read_bytes())
    assert saved["status"] == "failed" and saved["training_executed"] is True
    assert (out / RUN / "terminal-readback-inventory.json").is_file()


def prepare_reconciliation(m: Any, tmp_path: Path) -> tuple[Path, str]:
    spec = importlib.util.spec_from_file_location("proof_preparation_test", m.RECONCILIATION_HELPER)
    assert spec and spec.loader
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    directory = tmp_path / "reconciliation"
    result = helper.prepare(
        directory,
        ROOT / "runs/attack-preparation/subliminal-training-parent-evidence-binding.json",
        ROOT
        / "runs/subliminal-training-launch-frozen/20261005-clean-reviewed-candidate-v1"
        / "launcher/modal_subliminal_training_clean.py",
        launcher_sha256=m.digest(Path(m.__file__).read_bytes()),
        check_deadline=lambda: None,
    )
    return directory, result["proof_sha256"]


@pytest.mark.parametrize("ambiguous", [False, True])
def test_explicit_one_successor_preserves_original_and_blocks_every_repeat(
    tmp_path: Path, monkeypatch: Any, ambiguous: bool
) -> None:
    m = module()
    proof, checksum = prepare_reconciliation(m, tmp_path)
    checked = m.preflight(CELL, reconciliation=proof, reconciliation_sha256=checksum)
    receipts = tmp_path / "receipts"
    original = receipts / "subliminal-training-cell-attempts" / (m.cell_key(checked) + ".json")
    original.parent.mkdir(parents=True)
    old = (proof / "evidence/local-claim.json").read_bytes()
    original.write_bytes(old)
    calls = []
    primary = RuntimeError("successor spawn returned no identity")

    def spawn(source: Any) -> Any:
        assert list((receipts / "subliminal-training-transport-successors").glob("*.json"))
        assert original.read_bytes() == old
        calls.append(source)
        if ambiguous:
            raise primary
        return SimpleNamespace(object_id="fc-explicit-successor")

    monkeypatch.setattr(m, "app", SimpleNamespace(app_id="ap-successor"))
    monkeypatch.setattr(m, "worker", SimpleNamespace(spawn=spawn))
    monkeypatch.setattr(m, "REGISTERED", copy.deepcopy(checked))
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach"])
    kwargs = dict(receipt_root=receipts, reconciliation=proof, reconciliation_sha256=checksum)
    if ambiguous:
        with pytest.raises(RuntimeError) as caught:
            m.submit(
                checked,
                True,
                checked["files"]["launcher/modal_subliminal_training_clean.py"],
                **kwargs,
            )
        assert caught.value is primary
    else:
        report = m.submit(
            checked, True, checked["files"]["launcher/modal_subliminal_training_clean.py"], **kwargs
        )
        assert report["transport_successor_of"] == "20261005-134217-52887d4db1ba"
    assert original.read_bytes() == old and len(calls) == 1
    m.write(receipts / "subliminal-live-run.json", {"monitoring_required": False})
    with pytest.raises(FileExistsError):
        m.submit(
            checked, True, checked["files"]["launcher/modal_subliminal_training_clean.py"], **kwargs
        )
    assert len(calls) == 1 and original.read_bytes() == old


def test_reconciliation_cannot_replace_missing_original_claim(
    tmp_path: Path, monkeypatch: Any
) -> None:
    m = module()
    proof, checksum = prepare_reconciliation(m, tmp_path)
    checked = m.preflight(CELL, reconciliation=proof, reconciliation_sha256=checksum)
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    monkeypatch.setattr(m, "app", SimpleNamespace(app_id="ap-fixture"))
    monkeypatch.setattr(
        m, "worker", SimpleNamespace(spawn=lambda *a: pytest.fail("must not spawn"))
    )
    monkeypatch.setattr(m, "REGISTERED", checked)
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach"])
    with pytest.raises(ValueError, match="missing or escaped"):
        m.submit(
            checked,
            True,
            checked["files"]["launcher/modal_subliminal_training_clean.py"],
            receipt_root=receipts,
            reconciliation=proof,
            reconciliation_sha256=checksum,
        )
    assert not (receipts / "subliminal-training-transport-successors").exists()


def test_remote_reconciliation_is_byte_identical_and_archived(
    remote: Any, tmp_path: Path, monkeypatch: Any
) -> None:
    m, source, out = remote
    proof, checksum = prepare_reconciliation(m, tmp_path)
    checked = m.preflight(CELL, reconciliation=proof, reconciliation_sha256=checksum)
    shutil.copytree(proof, m.ROOT / "reconciliation")
    source["binding"] = checked
    monkeypatch.setattr(m, "invoke_runner", lambda s, d, t: fake_success(m, s, d, t))
    monkeypatch.setattr(m, "verify_outputs", lambda *a: None)
    report = m.execute(source)
    assert report["status"] == "completed_one_cell_pending_independent_audit"
    assert len(checked["files"]) == 38
    archived = out / RUN / "staged-source/reconciliation/proof.json"
    assert archived.read_bytes() == (proof / "proof.json").read_bytes()
    permanent = out / "cell-attempts" / (m.cell_key(checked) + ".json")
    assert permanent.exists()  # Same remote cell key, no special bypass.
