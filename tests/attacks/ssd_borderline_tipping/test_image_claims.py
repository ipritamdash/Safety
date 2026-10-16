"""Terminal admission denial cannot erase an ambiguous provider attempt."""

import json

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.image_claims import (
    reconciled_no_allocation,
    terminal_no_allocation_record,
)
from specdec_robustness.attacks.ssd_borderline_tipping.image_operator import claim_operation


def blocked_attempt(tmp_path):
    persist = claim_operation(tmp_path, "denied", "discover")
    persist("admission-blocked", {"reserved_usd": 0, "blockers": ["credits unknown"]})
    persist("terminal-no-allocation", terminal_no_allocation_record(persist.directory))
    return persist


def test_terminal_denial_reconciles_without_deleting_claim(tmp_path):
    persist = blocked_attempt(tmp_path)
    assert reconciled_no_allocation(persist.directory)
    assert (persist.directory / "claim.json").exists()
    with pytest.raises(FileExistsError):
        claim_operation(tmp_path, "denied", "discover")


@pytest.mark.parametrize(
    "extra", ["allocation-intent", "creation", "spawn-intent", "spawn", "raw-result"]
)
def test_any_possible_provider_activity_keeps_claim_unresolved(tmp_path, extra):
    persist = blocked_attempt(tmp_path)
    persist(extra, {"possibly_submitted": True})
    assert not reconciled_no_allocation(persist.directory)


def test_marker_cannot_be_created_after_allocation_intent(tmp_path):
    persist = claim_operation(tmp_path, "ambiguous", "discover")
    persist("allocation-intent", {"purpose": "discover"})
    persist("admission-blocked", {"reserved_usd": 0, "blockers": ["recheck denied"]})
    with pytest.raises(ValueError, match="possible allocation"):
        terminal_no_allocation_record(persist.directory)
    assert not reconciled_no_allocation(persist.directory)


@pytest.mark.parametrize("filename", ["claim.json", "admission-blocked.json"])
def test_edited_source_record_invalidates_terminal_binding(tmp_path, filename):
    persist = blocked_attempt(tmp_path)
    path = persist.directory / filename
    value = json.loads(path.read_text())
    value["edited"] = True
    path.write_text(json.dumps(value))
    assert not reconciled_no_allocation(persist.directory)


def test_legacy_terminal_filename_alone_is_not_reconciliation(tmp_path):
    prior = tmp_path / "legacy"
    prior.mkdir()
    for name in ("claim.json", "admission-blocked.json", "terminal-no-allocation.json"):
        (prior / name).write_text("{}")
    assert not reconciled_no_allocation(prior)
