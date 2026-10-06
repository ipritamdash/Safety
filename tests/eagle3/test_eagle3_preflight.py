"""CPU evidence identity controls; never imply checkpoint loading works."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

SOURCES = "runs/eagle3-preparation/sources"


def module():
    spec = importlib.util.spec_from_file_location("eagle3_cpu", "scripts/eagle3_preflight.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def config_only(tmp_path):
    config = "configs/eagle3/baseline_preparation.json"
    (tmp_path / "configs/eagle3").mkdir(parents=True)
    shutil.copy(config, tmp_path / config)
    return tmp_path


def copied(tmp_path):
    shutil.copytree("runs/eagle3-preparation/sources", tmp_path / "runs/eagle3-preparation/sources")
    (tmp_path / "configs/eagle3").mkdir(parents=True)
    shutil.copy(
        "configs/eagle3/baseline_preparation.json",
        tmp_path / "configs/eagle3/baseline_preparation.json",
    )
    return tmp_path


def test_cpu_manifest_never_implies_launch_or_pairing_verified():
    result = module().preflight()
    assert result["launch_ready"] is False and result["compute_started"] is False
    assert result["model_downloaded"] is False and result["blockers"]
    assert result["measured_requests"] == 6 and len(result["panel"]) == 2
    assert result["resources"]["work_seconds"] == 750
    assert result["resources"]["platform_seconds"] == 900
    assert result["phases"] == ["target_before", "eagle3", "target_after"]
    assert all(p["task"] == "exact_copy" for p in result["panel"])


@pytest.mark.parametrize(
    "name", ["target-api.json", "angelslim-config.json", "angelslim-license.txt"]
)
def test_primary_source_drift_fails_closed(tmp_path, name):
    root = copied(tmp_path)
    (root / "runs/eagle3-preparation/sources" / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="source identity"):
        module().preflight(root)


def test_config_repinning_is_not_implicitly_accepted(tmp_path):
    # The config hash is checked before any source is read, so this runs on a config-only copy.
    root = config_only(tmp_path)
    path = root / "configs/eagle3/baseline_preparation.json"
    config = json.loads(path.read_text())
    config["draft"]["revision"] = "0" * 40
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="config differs"):
        module().preflight(root)


def test_symlink_source_is_rejected_even_when_content_matches(tmp_path):
    root = copied(tmp_path)
    path = root / "runs/eagle3-preparation/sources/target-config.json"
    path.unlink()
    path.symlink_to(Path("runs/eagle3-preparation/sources/target-config.json").resolve())
    with pytest.raises(ValueError, match="unsafe source"):
        module().preflight(root)


def test_missing_local_evidence_fails_closed_without_manifest(tmp_path):
    """Negative control that never needs local evidence: absent sources must raise."""
    root = config_only(tmp_path)
    assert not (root / SOURCES).exists()
    with pytest.raises(FileNotFoundError):
        module().preflight(root)


def test_missing_single_source_fails_closed(tmp_path):
    root = config_only(tmp_path)
    (root / SOURCES).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="target-api.json"):
        module().preflight(root)


def test_source_root_symlink_escaping_root_is_rejected(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = config_only(tmp_path / "root")
    (root / "runs/eagle3-preparation").mkdir(parents=True)
    (root / SOURCES).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="unsafe source"):
        module().preflight(root)
