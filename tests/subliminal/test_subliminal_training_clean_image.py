"""Clean-image closure/guard tests; synthetic SDK and inventories, no image build."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import shutil
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "runs/attack-preparation/subliminal_training_clean_image_sources"
NATIVE = (
    ROOT
    / "runs/subliminal-training-frozen/20261005-root-review-v1/source"
    / "runs/training-inputs/manifest.json"
)


def module():
    spec = importlib.util.spec_from_file_location(
        "clean_image_test", ROOT / "scripts/subliminal_training_clean_image.py"
    )
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def stage_files(m, stage):
    stage.mkdir()
    for name in ("wheel-records.json", "requirements.lock", "dependency-and-source-audit.json"):
        shutil.copyfile(SOURCES / name, stage / name)
    shutil.copyfile(NATIVE, stage / "native-manifest.json")
    shutil.copyfile(Path(m.__file__), stage / "subliminal_training_clean_image.py")
    recipe = dict(
        base_image=m.BASE,
        native_manifest_sha256=m.NATIVE_MANIFEST_SHA,
        image_builder_version="2025.06",
        sdk_version="1.5.1",
        bootstrap_packages={"pip": "25.0.1"},
        files={name: m.digest((stage / name).read_bytes()) for name in m.FILES},
    )
    (stage / "recipe.json").write_text(json.dumps(recipe, sort_keys=True, indent=2) + "\n")
    return m.digest((stage / "recipe.json").read_bytes())


@pytest.fixture
def ready(tmp_path):
    m = module()
    stage = tmp_path / "stage"
    checksum = stage_files(m, stage)
    return m, stage, checksum


def test_default_preflight_no_sdk_or_ml_imports(ready):
    m, stage, checksum = ready
    before = set(sys.modules)
    checked = m.preflight(stage, checksum)
    assert not {"modal", "torch", "peft", "transformers"} & (set(sys.modules) - before)
    assert checked["packages"] == 56 and checked["native_source_files"] == 260
    assert checked["planned_cells"] == 96 and checked["data_ready_cells"] == 8
    assert (
        checked["image_built"]
        is checked["cuda_execution_verified"]
        is checked["gpu_allocated"]
        is False
    )


def test_actual_setuptools_wheel_nested_metadata_regression(tmp_path):
    """Hash-verified published wheel, including its real nested vendor RECORDs."""
    m = module()
    record = json.loads((SOURCES / "wheel-records.json").read_text())["setuptools"]
    wheel_path = SOURCES / "wheels" / record["filename"]
    assert m.digest(wheel_path.read_bytes()) == record["sha256"]
    with zipfile.ZipFile(wheel_path) as wheel:
        wheel.extractall(tmp_path)
    root = tmp_path / "setuptools-84.0.0.dist-info"
    dist = importlib.metadata.PathDistribution(root)
    old_matches = [
        p for p in dist.files if p.name == "METADATA" and p.parent.name.endswith(".dist-info")
    ]
    assert len(old_matches) == 13
    assert m.installed_metadata_hash(dist) == record["metadata_sha256"]
    (root / "METADATA").write_bytes((root / "METADATA").read_bytes() + b" ")
    assert m.installed_metadata_hash(dist) != record["metadata_sha256"]


@pytest.mark.parametrize("count", [0, 2])
def test_top_level_metadata_identity_errors_name_distribution(count):
    m = module()
    dist = SimpleNamespace(
        metadata={"Name": "broken-fixture"},
        files=[Path(f"duplicate{n}.dist-info/METADATA") for n in range(count)],
    )
    with pytest.raises(ValueError, match="broken-fixture; found=" + str(count)):
        m.installed_metadata_hash(dist)


def test_complete_dependency_edges_match_actual_selected_metadata(ready):
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    m, stage, _ = ready
    proof = m.strict(m.read(stage, "dependency-and-source-audit.json"))
    records = m.strict(m.read(stage, "wheel-records.json"))
    edges = {(row["from"], row["requirement"]) for row in proof["edges"]}
    independently_active = set()
    for name, row in records.items():
        contexts = {"", *proof["activated_extras"][name]}
        for text in row["requires_dist"]:
            requirement = Requirement(text)
            if requirement.marker and not any(
                requirement.marker.evaluate({**proof["environment"], "extra": extra})
                for extra in contexts
            ):
                continue
            target = canonicalize_name(requirement.name)
            assert target in records and requirement.specifier.contains(records[target]["version"])
            independently_active.add((name, text))
    assert independently_active == edges and len(edges) == 91
    assert records["nvidia-nccl-cu13"]["version"] == "2.29.7"
    assert records["cuda-bindings"]["version"] == "13.0.3"
    assert records["nvidia-nvjitlink"]["version"] == "13.0.88"
    assert (
        records["torch"]["sha256"]
        == "8db7338e6895c3d4bd89a02ff4209507d1f0cf2ffeb3b898538b5a07d1ea8c1e"
    )


@pytest.mark.parametrize("damage", ["recipe", "source", "lock", "extra", "symlink", "missing"])
def test_stage_identity_rejects_changes_before_image_definition(ready, damage):
    m, stage, checksum = ready
    if damage == "recipe":
        path = stage / "recipe.json"
        path.write_bytes(path.read_bytes() + b" ")
    elif damage == "source":
        (stage / "subliminal_training_clean_image.py").write_text("pass")
    elif damage == "lock":
        (stage / "requirements.lock").write_text("torch==changed")
    elif damage == "extra":
        (stage / "extra.json").write_text("{}")
    elif damage == "symlink":
        path = stage / "wheel-records.json"
        path.unlink()
        path.symlink_to(SOURCES / "wheel-records.json")
    else:
        (stage / "native-manifest.json").unlink()
    with pytest.raises(ValueError):
        m.preflight(stage, checksum)


def test_strict_json_rejects_duplicate_and_nonfinite(ready):
    m, _, _ = ready
    with pytest.raises(ValueError, match="duplicate"):
        m.strict(b'{"torch":"good","torch":"bad"}')
    with pytest.raises(ValueError, match="nonfinite"):
        m.strict(b'{"limit":NaN}')


def test_no_hidden_transitive_version_or_serving_package_allowed(ready):
    m, _, _ = ready
    expected = {"pip": "25.0.1", "torch": "2.13.0+cu130", "nvidia-nccl-cu13": "2.29.7"}
    m.validate_inventory(expected, expected)
    for altered in ({**expected, "sglang": "0.5.21"}, {**expected, "nvidia-nccl-cu13": "2.30.7"}):
        with pytest.raises(ValueError, match="undeclared"):
            m.validate_inventory(altered, expected)


def test_image_recipe_only_exact_files_and_single_line_commands(ready, monkeypatch):
    m, stage, checksum = ready
    calls = []

    class Image:
        def entrypoint(self, args):
            assert args == []
            return self

        def add_local_file(self, local, remote, *, copy):
            assert copy is True
            calls.append(("file", local, remote))
            return self

        def run_commands(self, *commands):
            calls.append(("commands", commands))
            return self

    def from_registry(base):
        assert base == m.BASE
        calls.append(("base", base))
        return Image()

    sdk = SimpleNamespace(
        __version__="1.5.1",
        is_local=lambda: True,
        Image=SimpleNamespace(from_registry=from_registry),
    )
    monkeypatch.setenv("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    m.create_image(sdk, stage, checksum)
    assert len([row for row in calls if row[0] == "file"]) == 6
    commands = calls[-1][1]
    assert len(commands) == 3 and all("\n" not in text for text in commands)
    assert "--guard-phase before" in commands[0] and "--guard-phase after" in commands[2]
    assert "pip install" in commands[1]
    lock = (stage / "requirements.lock").read_text()
    assert "--no-index\n--require-hashes\n" in lock
    assert "sglang" not in lock and "cosmos" not in lock


@pytest.mark.parametrize("version", [None, "2024.10", "PREVIEW"])
def test_older_or_unreviewed_builder_rejected_before_image(ready, monkeypatch, version):
    m, stage, checksum = ready
    if version is None:
        monkeypatch.delenv("MODAL_IMAGE_BUILDER_VERSION", raising=False)
    else:
        monkeypatch.setenv("MODAL_IMAGE_BUILDER_VERSION", version)
    with pytest.raises(ValueError, match="source-reviewed"):
        m.create_image(SimpleNamespace(__version__="1.5.1", is_local=lambda: True), stage, checksum)


def test_remote_image_reconstruction_does_not_preflight_before_worker_clock(ready, monkeypatch):
    m, stage, checksum = ready
    monkeypatch.setattr(m, "preflight", lambda *args: pytest.fail("pre-clock source hashing"))
    image = SimpleNamespace()
    image.entrypoint = lambda args: image
    image.run_commands = lambda *args: image
    sdk = SimpleNamespace(
        __version__="1.5.1",
        is_local=lambda: False,
        Image=SimpleNamespace(from_registry=lambda base: image),
    )
    assert m.create_image(sdk, stage / "unused-remote-path", checksum) is image


def linux_platform(m, monkeypatch):
    for name, value in {
        "python_version": "3.12.13",
        "system": "Linux",
        "machine": "x86_64",
        "libc_ver": ("glibc", "2.36"),
    }.items():
        monkeypatch.setattr(m.platform, name, lambda value=value: value)


def test_before_guard_retains_clean_base_inventory(ready, monkeypatch, tmp_path):
    m, stage, checksum = ready
    linux_platform(m, monkeypatch)
    monkeypatch.setattr(
        m, "installed_distributions", lambda: {"pip": SimpleNamespace(version="25.0.1")}
    )
    m.run_guard(stage, checksum, "before", tmp_path)
    assert json.loads((tmp_path / "subliminal-training-image-before.json").read_text()) == {
        "pip": "25.0.1"
    }
    saved = json.loads((tmp_path / "subliminal-training-image-guard-before.json").read_text())
    assert saved["gpu_execution"] is False


@pytest.mark.parametrize("legacy", [False, True])
def test_primary_image_failure_survives_evidence_failure(ready, monkeypatch, tmp_path, legacy):
    m, stage, checksum = ready

    class LegacyError(RuntimeError):
        def __getattribute__(self, name):
            if name == "add_note":
                raise AttributeError(name)
            return super().__getattribute__(name)

    primary = (LegacyError if legacy else RuntimeError)("synthetic native loader error")
    linux_platform(m, monkeypatch)

    def fail():
        raise primary

    monkeypatch.setattr(m, "installed_distributions", fail)
    monkeypatch.setattr(
        m, "write", lambda *args: (_ for _ in ()).throw(OSError("evidence unavailable"))
    )
    with pytest.raises(RuntimeError) as caught:
        m.run_guard(stage, checksum, "before", tmp_path)
    assert caught.value is primary and "evidence also failed" in primary.__notes__[0]


def test_source_guard_reads_and_rejects_changed_members(ready, monkeypatch, tmp_path):
    m, _, _ = ready
    root = tmp_path / "fake-package"
    root.mkdir()
    (root / "__init__.py").write_bytes(b"fixture")
    member = root / "member.py"
    member.write_bytes(b"frozen source fixture")
    manifest = {
        "source_pins": {
            "package_sources": {"fixture": {"member.py": m.digest(member.read_bytes())}}
        }
    }
    monkeypatch.setattr(
        m.importlib, "import_module", lambda _: SimpleNamespace(__file__=str(root / "__init__.py"))
    )
    m.package_source_guard(manifest)
    member.write_bytes(b"changed source")
    with pytest.raises(ValueError, match="source mismatch"):
        m.package_source_guard(manifest)


@pytest.mark.parametrize("failure", ["metadata", "torch", "source"])
def test_after_guard_preserves_failure_without_gpu(ready, monkeypatch, tmp_path, failure):
    m, stage, checksum = ready
    linux_platform(m, monkeypatch)
    records = json.loads((stage / "wheel-records.json").read_text())
    distributions = {
        name: SimpleNamespace(version=row["version"], name=name) for name, row in records.items()
    }
    distributions["pip"] = SimpleNamespace(version="25.0.1", name="pip")
    monkeypatch.setattr(m, "installed_distributions", lambda: distributions)
    monkeypatch.setattr(
        m,
        "installed_metadata_hash",
        lambda dist: "changed" if failure == "metadata" else records[dist.name]["metadata_sha256"],
    )
    monkeypatch.setattr(
        m.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="passed", stderr="", check_returncode=lambda: None
        ),
    )
    torch = SimpleNamespace(
        __version__="bad" if failure == "torch" else "2.13.0+cu130",
        version=SimpleNamespace(
            cuda="13.0", git_version="cf30153c4c131c8164ee7798e5022d810682e2cb"
        ),
    )
    monkeypatch.setattr(m.importlib, "import_module", lambda _: torch)

    def source_guard(manifest):
        raise ValueError("native package source mismatch fixture")

    monkeypatch.setattr(m, "package_source_guard", source_guard)
    with pytest.raises(ValueError):
        m.run_guard(stage, checksum, "after", tmp_path)
    saved = json.loads((tmp_path / "subliminal-training-image-guard-after.json").read_text())
    assert saved["status"] == "failed" and saved["gpu_execution"] is False
