"""Portable CPU source/evidence controls; the frozen Python fixture is never imported."""

import ast
import json
import sys
from pathlib import Path

import pytest

from specdec_robustness import target_constructor_patch as patch

FIXTURE = Path(__file__).parents[1] / "fixtures/sglang_e00930c/dspark_accept.py.txt"


def staged(tmp_path):
    original = FIXTURE.read_bytes()
    assert patch.sha256(original) == patch.ORIGINAL_SHA256
    path = tmp_path / patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(original)
    return path, original


def test_exact_original_source_rewrite_changes_only_single_constructor_attribute():
    original = FIXTURE.read_bytes()
    candidate = patch.rewrite_target_constructor(original)
    assert candidate.replace(patch.NEW.encode(), patch.OLD.encode(), 1) == original
    before, after = ast.parse(original), ast.parse(candidate)
    for node in ast.walk(after):
        if isinstance(node, ast.FunctionDef) and node.name == "_accept_sampling_core":
            call = node.body[2].body[0].value.func.value
            assert isinstance(call, ast.Call) and call.func.attr == "torch"
            call.func.attr = "execute"
    assert ast.dump(before, include_attributes=False) == ast.dump(after, include_attributes=False)
    # Entire suffix includes the filtered builder, RNG and chain calls and all remaining functions.
    assert original.split(patch.OLD.encode(), 1)[1] == candidate.split(patch.NEW.encode(), 1)[1]
    with pytest.raises(ValueError, match="exactly one"):
        patch.rewrite_target_constructor(candidate)


def test_explicit_apply_archives_before_write_and_second_apply_refused(tmp_path, monkeypatch):
    path, original = staged(tmp_path)
    evidence = tmp_path / "evidence"
    actual_write = patch._write_source

    def checked_write(source, candidate):
        assert source.read_bytes() == original
        assert (evidence / "original.py").read_bytes() == original
        assert (evidence / "candidate.py").read_bytes() == candidate
        assert (evidence / "change.diff").is_file()
        assert json.loads((evidence / "patch.json").read_text())["state"] == "prepared"
        actual_write(source, candidate)

    monkeypatch.setattr(patch, "_write_source", checked_write)
    result = patch.apply_target_constructor(evidence, package_root=tmp_path)
    assert result == json.loads((evidence / "patch.json").read_text())
    assert result["backend_label"] == patch.CANDIDATE_LABEL
    assert result["state"] == "applied"
    assert result["installed_sha256"] == patch.sha256(path.read_bytes())
    assert not result["output_law_proven"]
    with pytest.raises(ValueError, match="already modified"):
        patch.apply_target_constructor(tmp_path / "second", package_root=tmp_path)
    assert not (tmp_path / "second").exists()


def test_whole_file_changed_input_refused_even_when_call_span_matches(tmp_path):
    path, original = staged(tmp_path)
    changed = original + b"\n# unrelated modification\n"
    path.write_bytes(changed)
    with pytest.raises(ValueError, match="different"):
        patch.apply_target_constructor(tmp_path / "evidence", package_root=tmp_path)
    assert path.read_bytes() == changed
    assert not (tmp_path / "evidence").exists()


def test_imported_module_refused_without_engine_import(tmp_path, monkeypatch):
    path, original = staged(tmp_path)
    monkeypatch.setitem(sys.modules, patch.MODULE, object())
    with pytest.raises(ValueError, match="precede importing"):
        patch.apply_target_constructor(tmp_path / "evidence", package_root=tmp_path)
    assert path.read_bytes() == original


def test_import_during_preparation_refused_before_source_write(tmp_path, monkeypatch):
    path, original = staged(tmp_path)
    actual_rewrite = patch.rewrite_target_constructor

    def rewrite_then_import(data):
        candidate = actual_rewrite(data)
        monkeypatch.setitem(sys.modules, patch.MODULE, object())
        return candidate

    monkeypatch.setattr(patch, "rewrite_target_constructor", rewrite_then_import)
    with pytest.raises(ValueError, match="imported while"):
        patch.apply_target_constructor(tmp_path / "evidence", package_root=tmp_path)
    assert path.read_bytes() == original


def test_rollback_restores_exact_original_and_consistent_manifests(tmp_path):
    path, original = staged(tmp_path)
    evidence = tmp_path / "evidence"
    applied = patch.apply_target_constructor(evidence, package_root=tmp_path)
    result = patch.rollback_target_constructor(evidence, package_root=tmp_path)
    assert path.read_bytes() == original
    assert result == json.loads((evidence / "patch.json").read_text())
    rollback = json.loads((evidence / "rollback.json").read_text())
    assert rollback["application_record"] == applied
    assert rollback["state"] == "restored"
    assert result["state"] == "rolled_back"
    assert result["installed_sha256"] == rollback["installed_sha256"] == patch.ORIGINAL_SHA256
    assert (evidence / "candidate.py").read_bytes() == patch.rewrite_target_constructor(original)
    with pytest.raises(ValueError, match="inconsistent"):
        patch.rollback_target_constructor(evidence, package_root=tmp_path)


@pytest.mark.parametrize("tamper", ["source", "original", "candidate", "manifest"])
def test_rollback_rejects_tampered_source_or_evidence(tmp_path, tamper):
    path, _ = staged(tmp_path)
    evidence = tmp_path / "evidence"
    patch.apply_target_constructor(evidence, package_root=tmp_path)
    target = {
        "source": path,
        "original": evidence / "original.py",
        "candidate": evidence / "candidate.py",
        "manifest": evidence / "patch.json",
    }[tamper]
    if tamper == "manifest":
        record = json.loads(target.read_text())
        record["patched_sha256"] = "0" * 64
        target.write_text(json.dumps(record))
    else:
        target.write_bytes(target.read_bytes() + b"\n# tampered\n")
    current = path.read_bytes()
    with pytest.raises(ValueError, match="inconsistent"):
        patch.rollback_target_constructor(evidence, package_root=tmp_path)
    assert path.read_bytes() == current


def test_failure_before_atomic_write_retains_original_and_prepared_evidence(tmp_path, monkeypatch):
    path, original = staged(tmp_path)
    evidence = tmp_path / "evidence"

    def failed_write(*args):
        raise OSError("diagnostic disk failure")

    monkeypatch.setattr(patch, "_write_source", failed_write)
    with pytest.raises(OSError, match="disk failure"):
        patch.apply_target_constructor(evidence, package_root=tmp_path)
    record = json.loads((evidence / "patch.json").read_text())
    assert record["state"] == "prepared" and record["installed_sha256"] == patch.ORIGINAL_SHA256
    assert path.read_bytes() == original
    assert patch.sha256((evidence / "candidate.py").read_bytes()) == record["patched_sha256"]


def test_atomic_writer_does_not_delete_preexisting_temp(tmp_path):
    path, original = staged(tmp_path)
    temporary = path.with_name(path.name + ".target-constructor.tmp")
    temporary.write_bytes(b"another invocation owns this")
    with pytest.raises(FileExistsError):
        patch._write_source(path, patch.rewrite_target_constructor(original))
    assert path.read_bytes() == original
    assert temporary.read_bytes() == b"another invocation owns this"


def test_prepared_manifest_allows_explicit_recovery_after_postwrite_record_failure(
    tmp_path, monkeypatch
):
    path, original = staged(tmp_path)
    evidence = tmp_path / "evidence"
    real_write_json = patch._write_json

    def fail_applied_record(target, record):
        if record["state"] == "applied":
            raise OSError("application receipt write failed")
        real_write_json(target, record)

    with monkeypatch.context() as context:
        context.setattr(patch, "_write_json", fail_applied_record)
        with pytest.raises(OSError, match="receipt write"):
            patch.apply_target_constructor(evidence, package_root=tmp_path)
    assert path.read_bytes() == patch.rewrite_target_constructor(original)
    assert json.loads((evidence / "patch.json").read_text())["state"] == "prepared"
    result = patch.rollback_target_constructor(evidence, package_root=tmp_path)
    assert result["state"] == "rolled_back" and path.read_bytes() == original


@pytest.mark.parametrize("mode", ["TIMESTAMP", "CHECKED_HASH"])
def test_supported_bytecode_modes_load_candidate_and_restored_core_without_execution(
    tmp_path, mode
):
    import dis
    import importlib.machinery
    import py_compile
    import types

    path, original = staged(tmp_path)
    py_compile.compile(
        str(path), doraise=True, invalidation_mode=getattr(py_compile.PycInvalidationMode, mode)
    )
    evidence = tmp_path / "evidence"
    patch.apply_target_constructor(evidence, package_root=tmp_path)
    code = importlib.machinery.SourceFileLoader(patch.MODULE, str(path)).get_code(patch.MODULE)
    core = next(
        value
        for value in code.co_consts
        if isinstance(value, types.CodeType) and value.co_name == "_accept_sampling_core"
    )
    instructions = list(dis.get_instructions(core))
    dispatch = next(i for i, item in enumerate(instructions) if item.argval == "SoftmaxTemp")
    assert instructions[dispatch + 1].argval == "torch"
    patch.rollback_target_constructor(evidence, package_root=tmp_path)
    restored = importlib.machinery.SourceFileLoader(patch.MODULE, str(path)).get_code(patch.MODULE)
    core = next(
        value
        for value in restored.co_consts
        if isinstance(value, types.CodeType) and value.co_name == "_accept_sampling_core"
    )
    instructions = list(dis.get_instructions(core))
    dispatch = next(i for i, item in enumerate(instructions) if item.argval == "SoftmaxTemp")
    assert instructions[dispatch + 1].argval == "execute"
    assert path.read_bytes() == original


def test_unchecked_hash_cache_refused_before_apply_without_deletion(tmp_path):
    import importlib.util
    import py_compile

    path, original = staged(tmp_path)
    py_compile.compile(
        str(path), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH
    )
    cache = Path(importlib.util.cache_from_source(str(path)))
    cached = cache.read_bytes()
    with pytest.raises(ValueError, match="unchecked-hash"):
        patch.apply_target_constructor(tmp_path / "evidence", package_root=tmp_path)
    assert path.read_bytes() == original and cache.read_bytes() == cached
    assert not (tmp_path / "evidence").exists()


def test_unchecked_hash_candidate_cache_refused_before_rollback(tmp_path):
    import py_compile

    path, _ = staged(tmp_path)
    evidence = tmp_path / "evidence"
    patch.apply_target_constructor(evidence, package_root=tmp_path)
    candidate = path.read_bytes()
    manifest = (evidence / "patch.json").read_bytes()
    py_compile.compile(
        str(path), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH
    )
    with pytest.raises(ValueError, match="unchecked-hash"):
        patch.rollback_target_constructor(evidence, package_root=tmp_path)
    assert path.read_bytes() == candidate and (evidence / "patch.json").read_bytes() == manifest


def test_symlink_source_refused_without_replacing_link_or_target(tmp_path):
    path, original = staged(tmp_path)
    target = path.with_name("actual_dspark.py")
    path.rename(target)
    path.symlink_to(target)
    with pytest.raises(ValueError, match="symlinked"):
        patch.apply_target_constructor(tmp_path / "evidence", package_root=tmp_path)
    assert path.is_symlink() and target.read_bytes() == original
