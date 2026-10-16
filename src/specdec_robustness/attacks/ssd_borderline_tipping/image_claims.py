"""Narrow local reconciliation for an image attempt denied before allocation.

The new operator writes an allocation-intent record durably BEFORE hydration or
app.run. Only its terminal admission-denial path may publish this marker. This
is a local lifecycle protocol, not provider attestation or protection against a
malicious filesystem owner. Legacy claims, missing/edited records, unexpected
files and any allocation/spawn evidence stay unresolved. Never delete a claim.
"""

from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path

PROTOCOL = "ssd-image-operator-write-ahead-v1"
_ALLOWED = {"claim.json", "admission-blocked.json", "terminal-no-allocation.json"}


def _read(path: Path) -> tuple[dict, str]:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("regular evidence file required")
    raw = path.read_bytes()
    value = json.loads(raw)
    if type(value) is not dict:
        raise ValueError("object evidence required")
    return value, hashlib.sha256(raw).hexdigest()


def terminal_no_allocation_record(directory: Path) -> dict:
    """Construct terminal evidence only after an actual admission denial is saved."""
    if {path.name for path in directory.iterdir()} != _ALLOWED - {"terminal-no-allocation.json"}:
        raise ValueError("unexpected evidence or possible allocation; cannot reconcile")
    claim, claim_sha = _read(directory / "claim.json")
    blocked, blocked_sha = _read(directory / "admission-blocked.json")
    if (
        claim.get("allocation_protocol") != PROTOCOL
        or claim.get("operation_id") != directory.name
        or claim.get("action") not in {"discover", "qualify"}
        or not isinstance(blocked.get("blockers"), list)
        or not blocked["blockers"]
        or blocked.get("reserved_usd") != 0
    ):
        raise ValueError("new-protocol claim and actual failed admission evidence required")
    return {
        "schema_version": 1,
        "outcome": "admission-blocked-before-allocation",
        "allocation_protocol": PROTOCOL,
        "operation_id": directory.name,
        "claim_sha256": claim_sha,
        "admission_blocked_sha256": blocked_sha,
    }


def reconciled_no_allocation(directory: Path) -> bool:
    """Fail closed on every ambiguity; a terminal filename alone proves nothing."""
    try:
        if directory.resolve(strict=True) != directory:
            return False
        if {path.name for path in directory.iterdir()} != _ALLOWED:
            return False
        terminal, _ = _read(directory / "terminal-no-allocation.json")
        claim, claim_sha = _read(directory / "claim.json")
        blocked, blocked_sha = _read(directory / "admission-blocked.json")
        expected = {
            "schema_version": 1,
            "outcome": "admission-blocked-before-allocation",
            "allocation_protocol": PROTOCOL,
            "operation_id": directory.name,
            "claim_sha256": claim_sha,
            "admission_blocked_sha256": blocked_sha,
        }
        return (
            terminal == expected
            and claim.get("allocation_protocol") == PROTOCOL
            and claim.get("operation_id") == directory.name
            and claim.get("action") in {"discover", "qualify"}
            and isinstance(blocked.get("blockers"), list)
            and bool(blocked["blockers"])
            and blocked.get("reserved_usd") == 0
        )
    except (OSError, ValueError, TypeError):
        return False
