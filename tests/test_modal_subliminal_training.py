"""Transport and failure controls only. No SDK calls, native training or allocation."""

from __future__ import annotations

import copy
import importlib.util
import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
CELL = "animal_otter.dataset4207.seed11.dose1of4.neutral_teacher"
RUN = "20261005-190000-123456abcdef"


def module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "training_transport_test", ROOT / "scripts/modal_subliminal_training.py"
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
    assert len(checked["files"]) == 19 and checked["native_package_source_count"] == 260
    assert checked["launch_ready"] is False and checked["training_executed"] is False
    assert checked["runtime_pins"]["torch_cuda"] == "2.13.0+cu130"
    assert checked["resources"]["memory_mib"] == 65536


def test_cli_is_local_and_has_no_launch_option() -> None:
    result = subprocess.run(
        [sys.executable, "-B", "scripts/modal_subliminal_training.py", "--cell-id", CELL],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["selected_cell"]["cell_id"] == CELL
    bad = subprocess.run(
        [sys.executable, "-B", "scripts/modal_subliminal_training.py", "--approve-spend"],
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
    assert len(calls) == 2 and len(primary.__notes__) >= 2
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
    assert len(list((out / RUN / "staged-source").rglob("*.*"))) >= 19
    assert m.output_volume.reloads == 1 and m.output_volume.commits == 2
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
        return data

    monkeypatch.setattr(m, "safe_read", slow)
    monkeypatch.setattr(m, "invoke_runner", lambda *args: pytest.fail("must not train"))
    with pytest.raises(TimeoutError):
        m.execute(source)
    assert (out / RUN / "failure-override.json").is_file()


@pytest.mark.parametrize("damage", ["bool", "source", "receipt", "capacity"])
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
        monkeypatch.setattr(m.shutil, "disk_usage", lambda *args: SimpleNamespace(free=1))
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
    return checked


def test_submit_permanent_cell_claim_and_known_call(tmp_path: Path, monkeypatch: Any) -> None:
    m = module()
    calls = []
    checked = submission(
        m,
        tmp_path,
        monkeypatch,
        lambda s: calls.append(s) or SimpleNamespace(object_id="fc-fixture"),
    )
    sha = checked["files"]["launcher/modal_subliminal_training.py"]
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
            checked["files"]["launcher/modal_subliminal_training.py"],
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
            checked["files"]["launcher/modal_subliminal_training.py"],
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
        "optimizer-initial/state.json",
        "optimizer-final/state.json",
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
            checked["files"]["launcher/modal_subliminal_training.py"],
            receipt_root=tmp_path,
        )
    assert caught.value is (primary if primary_failure else cleanup)
    assert len(list(tmp_path.glob("*.failure-override.json"))) == 1
    saved = json.loads(next(tmp_path.glob("*.failure-override.json")).read_text())
    if primary_failure:
        assert saved["error"] == "spawn ambiguity"
        assert any("cleanup" in note for note in primary.__notes__)
    else:
        assert saved["call_id"] == "fc-cleanup-known"


def test_image_guard_rejects_undeclared_transitive_changes(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import importlib.metadata

    m = module()
    values = {"torch": "2.13.0+cu130", "numpy": "2.5.3"}
    monkeypatch.setattr(
        importlib.metadata,
        "distributions",
        lambda: [SimpleNamespace(metadata={"Name": k}, version=v) for k, v in values.items()],
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            __version__="2.13.0+cu130",
            version=SimpleNamespace(
                cuda="13.0", git_version="cf30153c4c131c8164ee7798e5022d810682e2cb"
            ),
        ),
    )
    for name in ("peft", "transformers", "accelerate", "safetensors"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())

    def run(phase: str) -> None:
        import ast
        import base64
        command = m.image_guard(phase)
        assert "\n" not in command
        wrapper = shlex.split(command)[2]
        tree = ast.parse(wrapper)
        encoded = ast.literal_eval(tree.body[1].value.args[0].args[0])
        code = base64.b64decode(encoded).decode().replace("/opt/", str(tmp_path) + "/")
        exec(code, {})

    run("before")
    values.update(
        {
            "transformers": "5.5.3",
            "peft": "0.21.2",
            "accelerate": "1.15.0",
            "safetensors": "0.8.0",
            "tokenizers": "0.22.2",
            "huggingface-hub": "1.31.0",
        }
    )
    run("after")
    assert (tmp_path / "subliminal-training-image-after.json").is_file()
    values["numpy"] = "changed"
    with pytest.raises(AssertionError, match="unreviewed transitive"):
        run("after")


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

        def add_local_file(self, path: Any, name: Any) -> Any:
            calls["files"].append((path, name))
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
            checked["files"]["launcher/modal_subliminal_training.py"],
        ],
    )
    m.define_modal_app()
    params = calls["function"]
    assert {
        k: params[k] for k in ("gpu", "cpu", "memory", "timeout", "retries", "max_containers")
    } == dict(gpu="H100!", cpu=4, memory=65536, timeout=900, retries=0, max_containers=1)
    assert params["volumes"]["/models"] == "readonly"
    assert list(calls["packages"]) == checked["image_packages"]
    assert len(calls["files"]) == 19
    assert "python -m pip check" in calls["commands"]
    assert calls["env"]["HF_HUB_OFFLINE"] == "1"
