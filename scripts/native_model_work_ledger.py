"""Shared process-safe pre-forward construction budget. Failed work stays charged."""

import fcntl
import json
import math
import os
import time
from pathlib import Path
from typing import Any, TextIO

KEYS = {"target_forwards", "draft_forwards", "target_tokens", "draft_tokens", "backward_calls"}


class WorkLedger:
    def __init__(
        self,
        path: str | Path,
        *,
        limits: dict[str, int] | None = None,
        deadline: float | None = None,
    ) -> None:
        self.path = Path(path)
        if limits is not None:
            if (
                set(limits) != KEYS
                or any(type(v) is not int or v < 0 for v in limits.values())
                or deadline is None
                or not math.isfinite(deadline)
                or not time.monotonic() < deadline
            ):
                raise ValueError(
                    "complete frozen model work limits and live shared deadline required"
                )
            with self.path.open("x") as f:
                f.write(json.dumps(dict(kind="contract", limits=limits, deadline=deadline)) + "\n")
                f.flush()
                os.fsync(f.fileno())
        self.snapshot()

    def _read(self, f: TextIO) -> tuple[dict[str, Any], dict[str, int], int]:
        f.seek(0)
        raw = f.read()
        if not raw.endswith("\n"):
            raise ValueError("torn work ledger; no further model work")
        rows = [json.loads(line) for line in raw.splitlines()]
        contract = rows[0]
        used = dict.fromkeys(KEYS, 0)
        if (
            not isinstance(contract, dict)
            or contract.get("kind") != "contract"
            or not isinstance(contract.get("limits"), dict)
            or set(contract["limits"]) != KEYS
            or any(type(v) is not int or v < 0 for v in contract["limits"].values())
            or type(contract.get("deadline")) not in (int, float)
            or not math.isfinite(contract["deadline"])
        ):
            raise ValueError("invalid frozen budget contract")
        active_scope = None
        scopes = {}
        for i, row in enumerate(rows[1:]):
            if row.get("kind") == "scope":
                limits = row.get("limits", {})
                if (
                    row.get("sequence") != i
                    or set(limits) != KEYS
                    or any(
                        type(v) is not int or v < 0 or v > contract["limits"][k]
                        for k, v in limits.items()
                    )
                    or row.get("start") != used
                    or not isinstance(row.get("name"), str)
                    or not row["name"]
                    or row["name"] in scopes
                ):
                    raise ValueError("invalid method budget scope")
                active_scope = row
                scopes[row["name"]] = dict.fromkeys(KEYS, 0)
                continue
            if row["sequence"] != i or set(row["charges"]) - KEYS:
                raise ValueError("work ledger sequence or charge differs")
            for k, v in row["charges"].items():
                if type(v) is not int or v < 0:
                    raise ValueError("invalid work charge")
                used[k] += v
            if active_scope is not None:
                scopes[active_scope["name"]] = {k: used[k] - active_scope["start"][k] for k in KEYS}
            if active_scope is not None and any(
                used[k] - active_scope["start"][k] > active_scope["limits"][k] for k in KEYS
            ):
                raise ValueError("overspent method budget scope")
            if row["used"] != used:
                raise ValueError("work ledger cumulative counts differ")
        if any(used[k] > contract["limits"][k] for k in KEYS):
            raise ValueError("overspent ledger")
        contract = dict(contract, active_scope=active_scope, scopes=scopes)
        return contract, used, len(rows) - 1

    def snapshot(self) -> dict[str, int]:
        with self.path.open("r") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            return self._read(f)[1]

    def contract(self) -> dict[str, Any]:
        with self.path.open("r") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            return self._read(f)[0]

    def scope_snapshot(self, name: str) -> dict[str, int]:
        return dict(self.contract()["scopes"][name])

    def require_scope(self, name: str) -> None:
        scope = self.contract()["active_scope"]
        if scope is None or scope["name"] != name:
            raise RuntimeError("callback budget scope is no longer active")

    def begin_scope(self, *, name: str, limits: dict[str, int]) -> dict[str, int]:
        """Add a sequential method/arm ceiling without refunding aggregate work."""
        with self.path.open("r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            contract, used, sequence = self._read(f)
            if (
                not isinstance(name, str)
                or not name
                or name in contract["scopes"]
                or set(limits) != KEYS
                or any(
                    type(v) is not int or v < 0 or v > contract["limits"][k]
                    for k, v in limits.items()
                )
            ):
                raise ValueError("method limits must fit aggregate budget")
            if time.monotonic() >= contract["deadline"]:
                raise TimeoutError("construction deadline before method scope")
            f.seek(0, os.SEEK_END)
            f.write(
                json.dumps(
                    dict(
                        kind="scope", sequence=sequence, name=name, limits=dict(limits), start=used
                    )
                )
                + "\n"
            )
            f.flush()
            os.fsync(f.fileno())
            return used

    def reserve(self, *, expected_scope: str | None = None, **charges: int) -> dict[str, int]:
        if (
            not charges
            or set(charges) - KEYS
            or any(type(v) is not int or v < 0 for v in charges.values())
        ):
            raise ValueError("explicit nonnegative model work charges required")
        with self.path.open("r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            contract, used, sequence = self._read(f)
            if time.monotonic() >= contract["deadline"]:
                raise TimeoutError("construction deadline before model work")
            scope = contract["active_scope"]
            if expected_scope is not None and (scope is None or scope["name"] != expected_scope):
                raise RuntimeError("callback budget scope is no longer active")
            for k, v in charges.items():
                if scope is not None and used[k] + v - scope["start"][k] > scope["limits"][k]:
                    raise RuntimeError("method work limit before forward")
                if used[k] + v > contract["limits"][k]:
                    raise RuntimeError("model work limit before forward")
            for k, v in charges.items():
                used[k] += v
            f.seek(0, os.SEEK_END)
            f.write(json.dumps(dict(sequence=sequence, charges=charges, used=used)) + "\n")
            f.flush()
            os.fsync(f.fileno())
            return used
