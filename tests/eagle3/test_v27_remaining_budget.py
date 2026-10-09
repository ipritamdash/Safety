"""Remaining-budget successor preserves study inputs and enforces its lower ceiling."""

import copy
import importlib.util
import json
import time
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RECEIPT = (
    ROOT / "runs/attack-preparation/eagle3-v27-local-preparation-20261009/preparation-receipt.json"
)


def module():
    spec = importlib.util.spec_from_file_location(
        "remaining_budget_transport", ROOT / "scripts/modal_eagle3_native_prototype_v27.py"
    )
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_exact_stage_and_unchanged_science():
    m = module()
    r = json.loads(RECEIPT.read_bytes())
    stage = Path(r["stage"])
    m.verify(stage, r["manifest_sha256"], r["source_sha256"], time.monotonic() + 30)
    original = json.loads(
        (
            ROOT / "runs/attack-preparation/eagle3-native-prototype-modal-v26/bundle/protocol.json"
        ).read_bytes()
    )
    new = json.loads((stage / "bundle/protocol.json").read_bytes())
    assert new["resources"]["work_seconds"] == m.RESOURCES["work_seconds"] == 8200
    assert new["resources"]["platform_seconds"] == m.RESOURCES["platform_seconds"] == 8800
    new["resources"] = original["resources"]
    assert new == original
    source = (ROOT / "scripts/modal_eagle3_native_prototype_v26.py").read_text()
    for before, after in r["transport_replacements"].items():
        source = source.replace(before, after)
    assert source == (stage / "transport.py").read_text()
    assert m.CLAIM == "eagle3-suh-integrated-prototype-v6"
    assert m.contract_record(r["source_sha256"])["maximum_cost_usd"] == 14
    assert Decimal(r["resource_upper_usd"]) < Decimal(14)


@pytest.mark.parametrize("fault", [None, "too_much_spent", "old_ceiling", "stale", "active"])
def test_fresh_allocation_boundaries(fault):
    m = module()
    r = json.loads(RECEIPT.read_bytes())
    old = ROOT / "runs/attack-preparation/eagle3-v25-allocation-20261008-232013/allocation.json"
    review = copy.deepcopy(json.loads(old.read_bytes()))
    review.update(
        manifest_sha256=r["manifest_sha256"],
        source_sha256=r["source_sha256"],
        checked_unix=time.time(),
        maximum_cost_usd=14.0,
        reserved_total_before_usd=15.85653438,
    )
    if fault == "too_much_spent":
        review["reserved_total_before_usd"] = 16.000001
    elif fault == "old_ceiling":
        review["maximum_cost_usd"] = 19.0
    elif fault == "stale":
        review["checked_unix"] -= 601
    elif fault == "active":
        review["active_tasks"] = 1
    raw = m.canonical(review)
    if fault is None:
        assert m.allocation(raw, m.sha(raw), r["manifest_sha256"], r["source_sha256"]) == review
    else:
        with pytest.raises(ValueError):
            m.allocation(raw, m.sha(raw), r["manifest_sha256"], r["source_sha256"])
