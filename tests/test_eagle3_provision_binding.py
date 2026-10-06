"""Historical source identity stays separate from future experiment identity."""

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "eagle_receipt_binding_test", "scripts/eagle3_provision_binding.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
ROOT = Path(__file__).resolve().parents[1]
RECEIPT = (
    ROOT
    / "runs/modal-evidence-raw/20261005-005204-0fae8b87d19f"
    / "20261005-005314-503329-2bf8470031dd/receipt.json"
)
HISTORICAL = ROOT / "runs/eagle3-frozen/20261005-reviewed-v2"
SHA = "839a48f5cd54ecc3e96b630af203cbd15ce2d5d9f7650dda0e2868a8d7d3943c"


def test_actual_receipt_binding_restores_process_imports():
    if not RECEIPT.exists() or not HISTORICAL.exists():
        pytest.skip("historical local evidence not distributed with repository")
    import specdec_robustness

    before = dict(sys.modules)
    path_before = list(sys.path)
    value = m.bind(RECEIPT, HISTORICAL, expected_receipt_sha256=SHA, deadline=time.monotonic() + 60)
    assert len(value["historical_source_files"]) == 104
    assert value["model_execution_started"] is False
    assert value["new_experiment_source_verified"] is False
    assert value["mounted_model_bytes_verified"] is False
    assert sys.modules["specdec_robustness"] is specdec_robustness
    assert sys.path == path_before
    for name, module in before.items():
        if name.startswith("specdec_robustness"):
            assert sys.modules[name] is module


@pytest.mark.parametrize("deadline", [float("nan"), float("inf"), True, -1])
def test_invalid_or_expired_deadline_refuses_before_receipt(deadline):
    with pytest.raises((ValueError, TimeoutError)):
        m.bind(Path("absent"), Path("absent"), expected_receipt_sha256=SHA, deadline=deadline)


def test_changed_receipt_refuses_before_imports(tmp_path):
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"status":"provisioning_complete"}')
    with pytest.raises(ValueError, match="bytes differ"):
        m.bind(receipt, tmp_path, expected_receipt_sha256=SHA, deadline=time.monotonic() + 60)


@pytest.mark.parametrize("name", ["../escape", "/absolute", "member"])
def test_unsafe_or_changed_historical_member_refuses(tmp_path, name):
    (tmp_path / "member").write_bytes(b"changed")
    with pytest.raises(ValueError):
        m.source_hashes(
            tmp_path, {name: hashlib.sha256(b"original").hexdigest()}, time.monotonic() + 60
        )


def test_symlink_source_refuses_even_matching_hash(tmp_path):
    (tmp_path / "original").write_bytes(b"original")
    (tmp_path / "link").symlink_to(tmp_path / "original")
    with pytest.raises(ValueError, match="not regular"):
        m.source_hashes(
            tmp_path, {"link": hashlib.sha256(b"original").hexdigest()}, time.monotonic() + 60
        )


def test_partial_closure_not_accepted_as_provisioned(tmp_path):
    p = tmp_path / "receipt.json"
    p.write_text(json.dumps({"source_files": {}}))
    with pytest.raises(ValueError, match="104-file"):
        m.bind(
            p,
            tmp_path,
            expected_receipt_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            deadline=time.monotonic() + 60,
        )
