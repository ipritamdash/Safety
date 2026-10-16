"""Fixture packages exercise exact hashes, module origins and resource limits."""

import hashlib

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.dependency_sources import (
    DEPENDENCY_SOURCE_CODE,
    collect_dependency_sources,
)
from specdec_robustness.attacks.ssd_borderline_tipping.provenance import verify_inventory


@pytest.fixture
def packages(tmp_path):
    site = tmp_path / "site-packages"
    locations = {}
    for module, relative in {
        "fastchat": "fastchat/__init__.py",
        "fastchat.conversation": "fastchat/conversation.py",
        "fastchat.model": "fastchat/model/__init__.py",
        "transformers": "transformers/__init__.py",
    }.items():
        path = site / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# " + module)
        locations[module] = str(path)
    (site / "transformers/extra.json").write_text("{}")
    return locations, [str(site)], []


def test_complete_inventory_matches_runtime_provenance_schema(packages):
    from pathlib import Path

    result = collect_dependency_sources(*packages)
    assert set(result["roots"]) == {"dependency_fastchat", "dependency_transformers"}
    assert result["modules"]["fastchat.model"] == {
        "root": "dependency_fastchat", "path": "model/__init__.py",
    }
    for key, root in result["roots"].items():
        assert verify_inventory(root=Path(root), expected=result["inventories"][key])["verified"]
    assert next(row for row in result["inventories"]["dependency_transformers"]
                if row["path"] == "extra.json")["sha256"] == hashlib.sha256(b"{}").hexdigest()


@pytest.mark.parametrize("limit", ["max_files", "max_bytes", "max_output_bytes"])
def test_limits_fail_closed(packages, limit):
    with pytest.raises(ValueError, match="limit"):
        collect_dependency_sources(*packages, **{limit: 1})


@pytest.mark.parametrize("kind", ["file", "directory", "module_origin"])
def test_symlinks_are_rejected(packages, tmp_path, kind):
    from pathlib import Path

    locations, sites, forbidden = packages
    root = Path(sites[0]) / "fastchat"
    if kind == "file":
        (root / "alias.py").symlink_to(root / "conversation.py")
    elif kind == "directory":
        (root / "alias").symlink_to(root / "model", target_is_directory=True)
    else:
        alias = tmp_path / "alias.py"
        alias.symlink_to(root / "conversation.py")
        locations["fastchat.conversation"] = str(alias)
    with pytest.raises(ValueError):
        collect_dependency_sources(locations, sites, forbidden)


def test_wrong_module_origin_or_staged_shadow_is_rejected(packages):
    locations, sites, _ = packages
    wrong = {**locations, "fastchat.model": locations["fastchat.conversation"]}
    with pytest.raises(ValueError, match="origin"):
        collect_dependency_sources(wrong, sites, [])
    with pytest.raises(ValueError, match="overlaps"):
        collect_dependency_sources(locations, sites, sites)


def test_executable_probe_code_has_no_project_dependency(packages):
    namespace = {}
    exec(DEPENDENCY_SOURCE_CODE, namespace)
    assert namespace["collect_dependency_sources"](*packages) == (
        collect_dependency_sources(*packages)
    )
