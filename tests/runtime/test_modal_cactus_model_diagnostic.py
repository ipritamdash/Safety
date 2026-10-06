"""CPU fault controls for the transport candidate; no Modal allocation."""

import hashlib
import json
import time

import modal_cactus_model_diagnostic as m
import pytest


@pytest.fixture
def stage(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    files = {}
    for name in [*m.SOURCES, *[f"prepared/member{i}" for i in range(24)]]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"frozen")
        files[name] = hashlib.sha256(b"frozen").hexdigest()
    contract = dict(
        image="im-audited",
        profile=m.PROFILE,
        limits=m.LIMITS,
        files=files,
        prepared_sha256="a" * 64,
        snapshots=dict(draft="/draft-cache/snapshot", target="/target-cache/snapshot"),
    )
    path = root / "contract.json"
    path.write_text(json.dumps(contract))
    return root, hashlib.sha256(path.read_bytes()).hexdigest(), contract


def test_stage_full_hash_closure(stage):
    root, sha, contract = stage
    assert m.validate(root, sha, time.monotonic() + 30) == contract
    (root / "prepared/member0").write_bytes(b"changed")
    with pytest.raises(ValueError, match="staged bytes differ"):
        m.validate(root, sha, time.monotonic() + 30)


def test_stage_extra_file_rejected(stage):
    root, sha, _ = stage
    (root / "unlisted").write_bytes(b"x")
    with pytest.raises(ValueError, match="closure"):
        m.validate(root, sha, time.monotonic() + 30)


def test_default_cli_never_imports_modal(stage, monkeypatch, capsys):
    root, sha, _ = stage
    monkeypatch.setattr(
        m.sys, "argv", ["candidate", "--stage", str(root), "--contract-sha256", sha]
    )
    monkeypatch.setattr(
        m.importlib, "import_module", lambda name: pytest.fail("unexpected import " + name)
    )
    m.main()
    assert json.loads(capsys.readouterr().out)["gpu_allocated"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("image_access_verified", False),
        ("assets_verified", False),
        ("no_duplicate_jobs", False),
        ("approved_within_existing_allowance", False),
        ("checked_unix", 0),
        ("contract_sha256", "wrong"),
        ("maximum_cost_usd", 5),
    ],
)
def test_allocation_requires_every_bound_gate(tmp_path, field, value):
    review = dict(
        profile=m.PROFILE,
        image="im-audited",
        contract_sha256="a" * 64,
        image_access_verified=True,
        assets_verified=True,
        no_duplicate_jobs=True,
        approved_within_existing_allowance=True,
        maximum_cost_usd=4,
        checked_unix=time.time(),
    )
    path = tmp_path / "allocation.json"
    path.write_text(json.dumps(review))
    assert m.allocation(path, "a" * 64, "im-audited") == review
    review[field] = value
    path.write_text(json.dumps(review))
    with pytest.raises(ValueError, match="review required"):
        m.allocation(path, "a" * 64, "im-audited")


@pytest.mark.parametrize("content", [b"{torn", b"{}", b"null"])
def test_failure_override_presence_overrides_completed_status(tmp_path, content):
    (tmp_path / "status.json").write_text(
        json.dumps(dict(status="completed_pending_independent_audit", completed_cases=16))
    )
    assert m.accept_child(tmp_path, 0)["completed_cases"] == 16
    (tmp_path / "failure-override.json").write_bytes(content)
    with pytest.raises(RuntimeError, match="overrides"):
        m.accept_child(tmp_path, 0)


def test_copy_full_raw_bytes_and_reject_symlink(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "raw.bin").write_bytes(bytes(range(256)))
    copied = m.copy_tree(source, tmp_path / "copy", time.monotonic() + 30)
    assert copied["raw.bin"]["sha256"] == hashlib.sha256(bytes(range(256))).hexdigest()
    (source / "link").symlink_to(source / "raw.bin")
    with pytest.raises(ValueError, match="nonregular"):
        m.copy_tree(source, tmp_path / "copy2", time.monotonic() + 30)


def test_double_failure_retains_primary_identity():
    primary = ValueError("model failure")

    def secondary():
        raise OSError("archive write failed")

    assert m.retain(primary, secondary, "archive") is primary
    assert "archive write failed" in " ".join(primary.__notes__)
    assert isinstance(m.retain(None, secondary, "archive"), OSError)


def test_claim_file_never_overwritten(tmp_path):
    pointer = tmp_path / "pointer.json"
    m.save(pointer, dict(status="reserved_no_retry"))
    with pytest.raises(FileExistsError):
        m.save(pointer, dict(status="replacement"))
    assert json.loads(pointer.read_bytes())["status"] == "reserved_no_retry"


def test_strict_json_rejects_ambiguous_status():
    with pytest.raises(ValueError, match="duplicate"):
        m.strict(b'{"status":"failed","status":"complete"}')


@pytest.mark.parametrize("raw", [b'{"nested":[1e999]}', b'{"x":NaN}'])
def test_nonfinite_json_rejected(raw):
    with pytest.raises(ValueError, match="nonfinite"):
        m.strict(raw)


@pytest.mark.parametrize("deadline", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_deadline_rejected(deadline):
    with pytest.raises(ValueError, match="finite"):
        m.remaining(deadline)


def test_committed_volume_readback_detects_mutation(tmp_path):
    from types import SimpleNamespace

    (tmp_path / "raw").write_bytes(b"original")
    calls = []

    def reload():
        calls.append("reload")
        (tmp_path / "raw").write_bytes(b"changed")

    volume = SimpleNamespace(commit=lambda: calls.append("commit"), reload=reload)
    with pytest.raises(ValueError, match="readback"):
        m.commit_readback(volume, tmp_path, time.monotonic() + 30)
    assert calls == ["commit", "reload"]


def test_serialized_transport_source_binding(tmp_path):
    import inspect

    source = tmp_path / m.SOURCES[1]
    source.parent.mkdir(parents=True)
    source.write_text(inspect.getsource(m.execute))
    m.executing_transport(tmp_path)
    source.write_text("def execute(contract_sha, run_id):\n    return {}\n")
    with pytest.raises(ValueError, match="serialized"):
        m.executing_transport(tmp_path)


def test_stop_escalates_term_to_kill_only_owned_group(monkeypatch):
    import signal
    import subprocess
    from types import SimpleNamespace

    signals = []

    def killpg(pid, sig):
        assert pid == 731
        signals.append(sig)
        if sig == 0:
            raise ProcessLookupError

    waits = []

    def wait(timeout):
        waits.append(timeout)
        if len(waits) == 1:
            raise subprocess.TimeoutExpired("owned", timeout)

    monkeypatch.setattr(m.os, "killpg", killpg)
    m.stop(SimpleNamespace(pid=731, wait=wait), time.monotonic() + 30)
    assert signals == [signal.SIGTERM, signal.SIGKILL, 0]
    assert all(0 < value <= 5 for value in waits)


def test_late_commit_deadline_is_failure(tmp_path, monkeypatch):
    from types import SimpleNamespace

    clock = [10.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])
    (tmp_path / "raw").write_bytes(b"preserved")
    volume = SimpleNamespace(
        commit=lambda: clock.__setitem__(0, 21),
        reload=lambda: pytest.fail("no readback after exhausted bound"),
    )
    with pytest.raises(TimeoutError):
        m.commit_readback(volume, tmp_path, 20)
    assert (tmp_path / "raw").read_bytes() == b"preserved"


def test_cloudpickle_bootstrap_without_local_source_file(tmp_path, monkeypatch):
    import inspect
    import pathlib
    import types

    cloudpickle = pytest.importorskip("modal._vendor.cloudpickle")
    stage = tmp_path / "stage"
    source = stage / "scripts/modal_cactus_model_diagnostic.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "import time\n"
        "def execute(contract_sha, run_id, *, started):\n"
        "    assert started <= time.monotonic()\n"
        "    return {'run_id': run_id, 'shared_start': started, 'staged': __file__}\n"
    )
    contract = {
        "files": {
            "scripts/modal_cactus_model_diagnostic.py": hashlib.sha256(
                source.read_bytes()
            ).hexdigest()
        }
    }
    raw = json.dumps(contract).encode()
    (stage / "contract.json").write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    namespace = {"__name__": "unavailable_serialized_transport", "Any": object}
    exec(
        compile(inspect.getsource(m.entrypoint), "/Users/unavailable/source.py", "exec"), namespace
    )
    original = namespace["entrypoint"]
    restored = cloudpickle.loads(cloudpickle.dumps(original))
    assert isinstance(restored, types.FunctionType)
    with pytest.raises(OSError):
        inspect.getsource(restored)

    class RedirectPath(type(tmp_path)):
        def __new__(cls, *args, **kwargs):
            if args == ("/opt/cactus",):
                return stage
            return super().__new__(cls, *args, **kwargs)

    monkeypatch.setattr(pathlib, "Path", RedirectPath)
    monkeypatch.setattr(m.sys, "dont_write_bytecode", False)
    before = {p.relative_to(stage) for p in stage.rglob("*")}
    result = restored(sha, "one-run")
    assert m.sys.dont_write_bytecode is False
    assert {p.relative_to(stage) for p in stage.rglob("*")} == before
    assert result["run_id"] == "one-run"
    assert result["staged"] == str(source)
    assert result["shared_start"] <= time.monotonic()
    source.write_text("raise RuntimeError('must not import changed source')\n")
    with pytest.raises(ValueError, match="transport SHA"):
        restored(sha, "no-retry")


@pytest.mark.parametrize("failure_phase", ["import", "execute"])
@pytest.mark.parametrize("initial_bytecode", [False, True])
def test_cold_stage_failure_restores_bytecode_setting(
    tmp_path, monkeypatch, failure_phase, initial_bytecode
):
    import pathlib
    import sys

    stage = tmp_path / "cold-stage"
    source = stage / "scripts/modal_cactus_model_diagnostic.py"
    source.parent.mkdir(parents=True)
    prefix = "import sys\nassert sys.dont_write_bytecode is True\n"
    body = (
        "raise RuntimeError('cold import failure')\n"
        if failure_phase == "import"
        else (
            "def execute(*args, **kwargs):\n"
            "    assert sys.dont_write_bytecode is True\n"
            "    raise RuntimeError('cold execution failure')\n"
        )
    )
    source.write_text(prefix + body)
    raw = json.dumps(
        {
            "files": {
                "scripts/modal_cactus_model_diagnostic.py": hashlib.sha256(
                    source.read_bytes()
                ).hexdigest()
            }
        }
    ).encode()
    (stage / "contract.json").write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()

    class RedirectPath(type(tmp_path)):
        def __new__(cls, *args, **kwargs):
            return stage if args == ("/opt/cactus",) else super().__new__(cls, *args, **kwargs)

    monkeypatch.setattr(pathlib, "Path", RedirectPath)
    monkeypatch.setattr(sys, "dont_write_bytecode", initial_bytecode)
    before = {p.relative_to(stage) for p in stage.rglob("*")}
    with pytest.raises(RuntimeError, match="cold"):
        m.entrypoint(sha, "failure-control")
    assert sys.dont_write_bytecode is initial_bytecode
    assert {p.relative_to(stage) for p in stage.rglob("*")} == before
    assert not list(stage.rglob("*.pyc"))


def test_volume_mount_symlink_uses_canonical_copy_and_readback(tmp_path):
    from types import SimpleNamespace

    physical = tmp_path / "modal" / "volumes" / "volume-id"
    physical.mkdir(parents=True)
    declared = tmp_path / "evidence"
    declared.symlink_to(physical, target_is_directory=True)
    out = m.evidence_output(declared, "immutable-run")
    assert out == physical / "immutable-run"
    receipt = json.loads((out / "evidence-mount.json").read_bytes())
    assert receipt["declared"] == str(declared)
    assert receipt["canonical"] == str(physical)
    source = tmp_path / "source"
    source.mkdir()
    (source / "contract.json").write_bytes(b"frozen contract")
    copied = m.copy_tree(source, out / "source", time.monotonic() + 30)
    assert copied["contract.json"]["sha256"] == hashlib.sha256(b"frozen contract").hexdigest()
    calls = []
    volume = SimpleNamespace(
        commit=lambda: calls.append("commit"), reload=lambda: calls.append("reload")
    )
    m.commit_readback(volume, out, time.monotonic() + 30)
    assert calls == ["commit", "reload"]
    # Resolving the designated SDK mount does not permit any descendant aliases.
    (out / "alias").symlink_to(out / "source", target_is_directory=True)
    with pytest.raises(ValueError, match="nonsymlink"):
        m.digest(out / "alias" / "contract.json", time.monotonic() + 30)
    with pytest.raises(ValueError, match="nonregular"):
        m.copy_tree(out, tmp_path / "invalid-copy", time.monotonic() + 30)
    with pytest.raises(ValueError, match="nonregular"):
        m.inventory(out, time.monotonic() + 30)


@pytest.mark.parametrize("run_id", ["..", ".", "", "../escape", "nested/run", "/absolute"])
def test_volume_output_rejects_unsafe_run_id(tmp_path, run_id):
    with pytest.raises(ValueError, match="run identifier"):
        m.evidence_output(tmp_path, run_id)


@pytest.fixture
def mounted_snapshots(tmp_path, monkeypatch):
    mounts = {}
    declared = {}
    for role in ("draft", "target"):
        physical = tmp_path / "volumes" / role
        (physical / "snapshots" / "pinned").mkdir(parents=True)
        alias = tmp_path / (role + "-cache")
        alias.symlink_to(physical, target_is_directory=True)
        mounts[role] = ("frozen-" + role + "-volume", str(alias))
        declared[role] = str(alias / "snapshots" / "pinned")
    monkeypatch.setattr(m, "MOUNTS", mounts)
    return declared


def test_sdk_snapshot_alias_resolved_only_at_mount(mounted_snapshots):
    from pathlib import Path

    operands = m.snapshot_operands(mounted_snapshots)
    for role, record in operands.items():
        assert record["declared_snapshot"] == mounted_snapshots[role]
        assert record["volume"] == "frozen-" + role + "-volume"
        path = Path(record["canonical_snapshot"])
        assert path.is_dir() and not any(p.is_symlink() for p in (path, *path.parents))
        assert record["read_only_mount_required"] is True


@pytest.mark.parametrize("kind", ["snapshot_alias", "ancestor_alias", "outside", "traversal"])
def test_snapshot_alias_or_escape_refused(mounted_snapshots, tmp_path, kind):
    from pathlib import Path

    snapshot = Path(mounted_snapshots["draft"])
    physical = snapshot.resolve()
    if kind == "snapshot_alias":
        physical.rmdir()
        physical.symlink_to(tmp_path, target_is_directory=True)
    elif kind == "ancestor_alias":
        physical.rmdir()
        physical.parent.rmdir()
        physical.parent.symlink_to(tmp_path, target_is_directory=True)
    elif kind == "outside":
        mounted_snapshots["draft"] = str(tmp_path)
    else:
        mounted_snapshots["draft"] = str(snapshot.parent / ".." / "snapshots" / "pinned")
    with pytest.raises(ValueError):
        m.snapshot_operands(mounted_snapshots)
