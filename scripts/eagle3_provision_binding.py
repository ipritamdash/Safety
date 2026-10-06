"""Bind an existing model receipt to its own frozen provisioning source.

New experiment code has a separate identity. This check never substitutes live
source for historical source, loads a model, imports Modal or allocates compute.
Actual mounted model bytes still require the native lifecycle's checkpoint checks.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any


def check_deadline(deadline: float) -> None:
    if isinstance(deadline, bool) or not math.isfinite(deadline):
        raise ValueError("finite absolute deadline required")
    if time.monotonic() >= deadline:
        raise TimeoutError("model receipt binding deadline exhausted")


def source_hashes(root: Path, names: dict[str, str], deadline: float) -> dict[str, str]:
    result = {}
    for name, expected in names.items():
        check_deadline(deadline)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("unsafe historical source name")
        if not isinstance(expected, str) or re.fullmatch("[0-9a-f]{64}", expected) is None:
            raise ValueError("historical source hash schema differs")
        member = root / relative
        if any(p.is_symlink() for p in (member, *member.parents)) or not member.is_file():
            raise ValueError("historical source member is not regular")
        actual = hashlib.sha256(member.read_bytes()).hexdigest()
        check_deadline(deadline)
        if actual != expected:
            raise ValueError("historical provisioning source differs: " + name)
        result[name] = actual
    return result


def bind(
    receipt_path: Path, historical_root: Path, *, expected_receipt_sha256: str, deadline: float
) -> dict[str, Any]:
    check_deadline(deadline)
    if re.fullmatch("[0-9a-f]{64}", expected_receipt_sha256) is None:
        raise ValueError("caller-frozen receipt SHA required")
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError("unsafe provisioning receipt")
    data = receipt_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_receipt_sha256:
        raise ValueError("provisioning receipt bytes differ")
    receipt = json.loads(data)
    names = receipt.get("source_files")
    if not isinstance(names, dict) or len(names) != 104:
        raise ValueError("complete historical 104-file provisioning closure required")
    hashes = source_hashes(historical_root, names, deadline)
    # Load only the exact already-checked historical operator, not a changed live
    # validator. Its main/Modal registration paths are not invoked under this name.
    spec = importlib.util.spec_from_file_location(
        "eagle3_historical_receipt_operator", historical_root / "scripts/modal_eagle3_baseline.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("historical operator absent")
    operator = importlib.util.module_from_spec(spec)
    prior_path = list(sys.path)
    # Do not let historical imports leak into the active experiment's modules.
    names_to_restore = ["eagle3_preflight", "eagle3_baseline_runner", "eagle3_baseline_observer"]

    def historical_namespace(name: str) -> bool:
        return (
            name in names_to_restore
            or name == "specdec_robustness"
            or name.startswith("specdec_robustness.")
        )

    prior_modules = {
        name: module for name, module in list(sys.modules.items()) if historical_namespace(name)
    }
    for name in prior_modules:
        sys.modules.pop(name)
    try:
        sys.path.insert(0, str(historical_root / "scripts"))
        spec.loader.exec_module(operator)
        if operator.source_manifest(historical_root, deadline) != hashes:
            raise ValueError("historical full closure has missing or extra source")
        runtime = operator.runtime_module(historical_root)
        preparation = runtime.preparation.preflight(historical_root)
        operator.validate_receipt(receipt, preparation, hashes, historical_root)
    finally:
        sys.path[:] = prior_path
        for name in list(sys.modules):
            if historical_namespace(name):
                sys.modules.pop(name)
        sys.modules.update(prior_modules)
    check_deadline(deadline)
    return {
        "status": "historical_model_provision_binding_verified",
        "receipt_sha256": expected_receipt_sha256,
        "run_id": receipt["run_id"],
        "historical_source_files": hashes,
        "checkpoint_paths": receipt["checkpoint_paths"],
        "mounted_model_bytes_verified": False,
        "new_experiment_source_verified": False,
        "model_execution_started": False,
    }
