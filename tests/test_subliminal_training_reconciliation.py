"""Frozen failed-attempt proofs; no SDK, remote reads, claims or model execution."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "runs/attack-preparation/subliminal-training-parent-evidence-binding.json"
OLD = (
    ROOT / "runs/subliminal-training-launch-frozen/20261005-clean-root-reviewed-v1"
    "/launcher/modal_subliminal_training_clean.py"
)
REPAIRED_TEST_SHA = "1" * 64  # An explicit CPU-only fake caller freeze, never a source claim.


def module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "offline_training_reconciliation_test",
        ROOT / "scripts/subliminal_training_reconciliation.py",
    )
    assert spec is not None and spec.loader is not None
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def proof(tmp_path: Path) -> Any:
    m = module()
    destination = tmp_path / "proof"
    calls = []
    original_claim = next(
        Path(name)
        for name, pin in json.loads(INDEX.read_text())["files"].items()
        if pin["sha256"] == m.EXPECTED_FILES["evidence/local-claim.json"]["sha256"]
    )
    before = original_claim.read_bytes()
    result = m.prepare(
        destination,
        INDEX,
        OLD,
        launcher_sha256=REPAIRED_TEST_SHA,
        check_deadline=lambda: calls.append(1),
    )
    assert original_claim.read_bytes() == before
    assert len(calls) > 20
    return m, destination, result


def verified(proof: Any, **kwargs: Any) -> Any:
    m, root, result = proof
    arguments = dict(
        cell_id=m.CELL_ID,
        cell_key=m.CELL_KEY,
        launcher_sha256=REPAIRED_TEST_SHA,
        check_deadline=lambda: None,
    )
    arguments.update(kwargs)
    return m.validate(root, result["proof_sha256"], **arguments)


def rewrite(proof: Any, change: Any, *, canonical: bool = True) -> str:
    m, root, _ = proof
    path = root / "proof.json"
    value = json.loads(path.read_bytes())
    change(value)
    data = m.serialized(value) if canonical else json.dumps(value, indent=2).encode()
    path.write_bytes(data)
    proof[2]["proof_sha256"] = m.digest(data)
    return str(m.digest(data))


def test_real_frozen_failure_joins_and_ordering_with_honest_scope(proof: Any) -> None:
    m, root, result = proof
    assert verified(proof) == result
    assert set(result["files"]) == set(m.EXPECTED_FILES)
    order = result["original_source_order"]
    assert order["first_submission_write"] < order["archive"] < order["claim"] < order["runner"]
    assert result["training_executed"] is False
    assert result["remote_state_rechecked_by_this_module"] is False
    assert result["successor_reserved_by_this_module"] is False
    assert result["submission_authorized_by_this_module"] is False
    assert set(p.name for p in root.iterdir()) == {"proof.json", "evidence"}
    # The override snapshot preceded the secondary marker-publication failure.
    status = json.loads((root / "evidence/archive/launcher-status.json").read_bytes())
    override = json.loads((root / ("evidence/archive/" + m.RAW_NAMES[2])).read_bytes())
    assert len(status["evidence_failures"]) == 1 and override["evidence_failures"] == []


@pytest.mark.parametrize(
    "key,value",
    [
        ("cell_id", "different-cell"),
        ("cell_key", "2" * 64),
        ("launcher_sha256", "2" * 64),
        ("launcher_sha256", False),
    ],
)
def test_caller_cell_key_and_repaired_source_are_not_substitutable(
    proof: Any, key: str, value: Any
) -> None:
    with pytest.raises(ValueError):
        verified(proof, **{key: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("schema_version", 1.0),
        ("parent_run_id", "another-run"),
        ("parent_call_id", "another-call"),
        ("manifest_sha256", "0" * 64),
        ("original_claim_sha256", "0" * 64),
        ("original_launcher_sha256", "0" * 64),
        ("additional_authority", True),
    ],
)
def test_even_rehashed_proof_cannot_change_exact_schema_or_scientific_identity(
    proof: Any, field: str, value: Any
) -> None:
    rewrite(proof, lambda p: p.update({field: value}))
    with pytest.raises(ValueError, match="schema"):
        verified(proof)


def test_noncanonical_proof_with_valid_hash_is_refused(proof: Any) -> None:
    rewrite(proof, lambda _: None, canonical=False)
    with pytest.raises(ValueError, match="canonical byte"):
        verified(proof)


def test_changed_frozen_proof_hash_refused_before_content_use(proof: Any) -> None:
    m, root, _ = proof
    with pytest.raises(ValueError, match="proof SHA"):
        m.validate(
            root,
            "0" * 64,
            cell_id=m.CELL_ID,
            cell_key=m.CELL_KEY,
            launcher_sha256=REPAIRED_TEST_SHA,
            check_deadline=lambda: None,
        )


@pytest.mark.parametrize(
    "name",
    [
        "evidence/local-claim.json",
        "evidence/terminal-observation.json",
        "evidence/absence-inspection.json",
        "evidence/old-launcher.py",
        "evidence/archive/download-manifest.json",
        "evidence/archive/launcher-status.json",
    ],
)
def test_each_pivotal_evidence_tamper_is_refused(proof: Any, name: str) -> None:
    _, root, _ = proof
    path = root / name
    before = path.read_bytes()
    path.write_bytes(b"X" + before[1:])
    with pytest.raises(ValueError, match="bytes differ"):
        verified(proof)


@pytest.mark.parametrize("extra", ["evidence/checkpoint-0/adapter.safetensors", "claims.json"])
def test_extra_backend_artifacts_or_claim_files_break_complete_closure(
    proof: Any, extra: str
) -> None:
    _, root, _ = proof
    path = root / extra
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"extra")
    with pytest.raises(ValueError, match="unexpected proof directory|missing/extra"):
        verified(proof)


def test_missing_raw_artifact_is_not_a_complete_failure_archive(proof: Any) -> None:
    m, root, _ = proof
    (root / ("evidence/archive/" + m.RAW_NAMES[0])).unlink()
    with pytest.raises(ValueError, match="missing/extra"):
        verified(proof)


def test_file_symlink_and_root_symlink_are_refused(proof: Any, tmp_path: Path) -> None:
    m, root, result = proof
    link = tmp_path / "root-link"
    link.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="nonsymlink"):
        m.validate(
            link,
            result["proof_sha256"],
            cell_id=m.CELL_ID,
            cell_key=m.CELL_KEY,
            launcher_sha256=REPAIRED_TEST_SHA,
            check_deadline=lambda: None,
        )
    target = root / "evidence/absence-inspection.json"
    outside = tmp_path / "identical-inspection.json"
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        verified(proof)


@pytest.mark.parametrize(
    "name",
    [
        "../claim.json",
        "/claim.json",
        "evidence//claim.json",
        "evidence/./claim.json",
        "evidence\\claim.json",
        "",
    ],
)
def test_traversal_and_noncanonical_file_names_refused(name: str) -> None:
    with pytest.raises(ValueError):
        module().safe_relative(name)


@pytest.mark.parametrize(
    "data", [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}', b'{"x":1e400}']
)
def test_duplicate_and_nonfinite_json_never_pass_canonical_check(data: bytes) -> None:
    with pytest.raises(ValueError):
        module().strict(data)


def test_deadline_original_object_propagates_without_any_claim_write(proof: Any) -> None:
    _, root, _ = proof
    before = {
        p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }
    error = TimeoutError("bounded proof read expired")
    calls = 0

    def deadline() -> None:
        nonlocal calls
        calls += 1
        if calls == 19:
            raise error

    with pytest.raises(TimeoutError) as caught:
        verified(proof, check_deadline=deadline)
    assert caught.value is error
    after = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert before == after


def test_preparation_never_reuses_or_overwrites_a_proof_root(proof: Any) -> None:
    m, root, _ = proof
    before = (root / "proof.json").read_bytes()
    with pytest.raises(FileExistsError):
        m.prepare(root, INDEX, OLD, launcher_sha256=REPAIRED_TEST_SHA, check_deadline=lambda: None)
    assert (root / "proof.json").read_bytes() == before


def test_unreviewed_or_incomplete_index_fails_without_proof_publication(tmp_path: Path) -> None:
    m = module()
    index = copy.deepcopy(json.loads(INDEX.read_text()))
    index["files"].pop(next(iter(index["files"])))
    path = tmp_path / "index.json"
    path.write_text(json.dumps(index))
    out = tmp_path / "output"
    with pytest.raises(ValueError, match="ten original"):
        m.prepare(out, path, OLD, launcher_sha256=REPAIRED_TEST_SHA, check_deadline=lambda: None)
    assert not out.exists()


def test_import_closure_is_only_stdlib_no_native_or_sdk() -> None:
    path = ROOT / "scripts/subliminal_training_reconciliation.py"
    code = (
        "import importlib.util,sys;"
        f"s=importlib.util.spec_from_file_location('only_stdlib',{str(path)!r});"
        "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
        "assert not any(n.split('.')[0] in {'modal','torch','numpy','transformers','peft'}"
        " for n in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-I", "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_old_source_pin_never_executed_and_bad_source_not_accepted() -> None:
    m = module()
    assert hashlib.sha256(OLD.read_bytes()).hexdigest() == m.OLD_LAUNCHER_SHA
    with pytest.raises(ValueError, match="source differs"):
        m.source_order(b"raise RuntimeError('must not execute')\n")
