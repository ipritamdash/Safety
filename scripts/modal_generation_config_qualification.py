"""CPU-only official generation-config resolution; no model or generation calls."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any, cast

PROFILE = "pranshu0319"
OUTPUT_VOLUME = "sd-generation-config-qualification-v1"
CLAIM = "generation-config-qualified-image-v1"


def sha(path: Path, deadline: float | None = None) -> str:
    if deadline is not None:
        check(deadline)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
            if deadline is not None:
                check(deadline)
    if deadline is not None:
        check(deadline)
    return digest.hexdigest()


def preflight(
    stage: Path, source_sha: str, contract_sha: str, *, deadline: float | None = None
) -> dict[str, Any]:
    if sha(Path(__file__), deadline) != source_sha:
        raise ValueError("reviewed transport source differs")
    contract = json.loads((stage / "generation-contract.json").read_bytes())
    data = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(data).hexdigest() != contract_sha or contract["profile"] != PROFILE:
        raise ValueError("reviewed contract differs")
    for name, expected in contract["source_files"].items():
        relative = Path(name)
        path = stage / relative
        if relative.is_absolute() or ".." in relative.parts or path.is_symlink():
            raise ValueError("unsafe frozen source")
        if sha(path, deadline) != expected:
            raise ValueError("frozen source differs")
    return cast(dict[str, Any], contract)


def durable(path: Path, value: dict[str, Any], *, local: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    if local:
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def worker(contract_sha: str, run_id: str, transport_sha: str) -> dict[str, Any]:
    started = time.monotonic()
    if run_id != CLAIM:
        raise ValueError("fixed qualification run identity differs")
    import sys

    prior = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        root = Path("/opt/generation-config")
        path = root / "scripts/modal_generation_config_qualification.py"
        if hashlib.sha256(path.read_bytes()).hexdigest() != transport_sha:
            raise ValueError("executing frozen transport differs")
        spec = importlib.util.spec_from_file_location("frozen_qualification_transport", path)
        if spec is None or spec.loader is None:
            raise ImportError("frozen transport absent")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return cast(dict[str, Any], module.execute(contract_sha, run_id, started))
    except BaseException as error:
        try:
            import modal  # type: ignore[import-not-found]

            destination = Path("/evidence").resolve(strict=True) / run_id
            if not destination.exists():
                destination.mkdir()
                with (destination / "failure-override.json").open("x") as stream:
                    json.dump({"status": "failed", "error": repr(error)}, stream)
                modal.Volume.from_name(OUTPUT_VOLUME).commit()
        except BaseException as secondary:
            if hasattr(error, "add_note"):
                error.add_note("bootstrap evidence failure: " + repr(secondary))
        raise
    finally:
        sys.dont_write_bytecode = prior


def check(deadline: float) -> None:
    import math

    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        raise TimeoutError("generation configuration qualification deadline exhausted")


def inventory(root: Path, deadline: float) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        check(deadline)
        if path.is_symlink():
            raise ValueError("evidence symlink forbidden")
        if path.is_file():
            result[str(path.relative_to(root))] = sha(path)
            check(deadline)
    return result


def resolve_configs(assets: Path, kwargs_by_mode: dict[str, Any]) -> dict[str, Any]:
    """Run only official configuration loading/resolution with no model instance."""
    from types import SimpleNamespace

    from transformers import GenerationConfig, Qwen3Config  # type: ignore[import-not-found]
    from transformers.generation.utils import GenerationMixin  # type: ignore[import-not-found]

    config = Qwen3Config.from_pretrained(assets, local_files_only=True)
    generation = GenerationConfig.from_pretrained(assets, local_files_only=True)
    holder = SimpleNamespace(config=config, generation_config=generation)
    resolved = {}
    for mode, kwargs in kwargs_by_mode.items():
        result, unused = GenerationMixin._prepare_generation_config(holder, None, **kwargs)
        resolved[mode] = {
            "input_kwargs": kwargs,
            "resolved": result.to_dict(),
            "unused_kwargs": unused,
        }
    return {
        "loaded_generation_config": generation.to_dict(),
        "loaded_model_config": config.to_dict(),
        "modes": resolved,
        "model_execution": False,
        "native_generation": False,
        "scope": (
            "prospective CPU source inference; not direct historical GPU resolved-config capture"
        ),
    }


def execute(contract_sha: str, run_id: str, started: float) -> dict[str, Any]:
    import modal

    deadline = started + 30
    check(deadline)
    root = Path("/opt/generation-config")
    destination = Path("/evidence").resolve(strict=True) / run_id
    destination.mkdir(parents=True, exist_ok=False)
    volume = modal.Volume.from_name(OUTPUT_VOLUME)
    try:
        contract = preflight(root, sha(Path(__file__), deadline), contract_sha, deadline=deadline)
        check(deadline)
        durable(destination / "contract.json", contract, local=False)
        for name, expected in contract["source_files"].items():
            path = destination / "source" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((root / name).read_bytes())
            if sha(path) != expected:
                raise ValueError("archived source differs")
            check(deadline)
        import transformers

        if transformers.__version__ != "5.5.3":
            raise ValueError("qualified Transformers version differs")
        package = Path(transformers.__file__).parent
        source_records = {}
        for name in contract["transformers_files"]:
            source = package / name
            data = source.read_bytes()
            actual = hashlib.sha256(data).hexdigest()
            expected = contract["previously_qualified_sources"].get(name)
            if expected is not None and actual != expected:
                raise ValueError("previously qualified Transformers source differs")
            path = destination / "transformers" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            source_records[name] = {
                "sha256": actual,
                "bytes": len(data),
                "previously_qualified": expected is not None,
            }
            check(deadline)
        result = resolve_configs(root / "assets", contract["kwargs_by_mode"])
        check(deadline)
        durable(destination / "resolution.json", result, local=False)
        receipt = {
            "status": "generation_config_qualification_complete",
            "profile": PROFILE,
            "image": contract["image"],
            "transformers_version": str(transformers.__version__),
            "transformers_sources": source_records,
            "contract_sha256": contract_sha,
            "gpu_allocated": False,
            "model_execution": False,
            "native_generation": False,
            "historical_capture_gap_preserved": True,
        }
        durable(destination / "receipt.json", receipt, local=False)
        preflight(root, sha(Path(__file__), deadline), contract_sha, deadline=deadline)
        expected_inventory = inventory(destination, deadline)
        volume.commit()
        check(deadline)
        volume.reload()
        if inventory(destination, deadline) != expected_inventory:
            raise ValueError("committed configuration evidence differs")
        check(deadline)
        return cast(dict[str, Any], json.loads(json.dumps(receipt, allow_nan=False)))
    except BaseException as error:
        try:
            durable(
                destination / "failure-override.json",
                {"status": "failed", "error": repr(error)},
                local=False,
            )
            volume.commit()
        except BaseException as secondary:
            if hasattr(error, "add_note"):
                error.add_note("configuration evidence failure: " + repr(secondary))
        raise


def serialized_worker() -> Any:
    """Load a private module namespace so SDK serialization includes bootstrap code.

    Keeping this namespace out of sys.modules makes cloudpickle serialize the
    function by value rather than importing a local module name on the worker.
    All substantive execution still loads the hash-bound staged transport.
    """
    spec = importlib.util.spec_from_file_location(
        "eagle3_qualification_serialized_bootstrap", Path(__file__)
    )
    if spec is None or spec.loader is None:
        raise ImportError("serialized bootstrap source missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.worker


def launch(
    stage: Path,
    source_sha: str,
    contract_sha: str,
    allocation: Path,
    allocation_sha: str,
    receipts: Path,
) -> dict[str, Any]:
    contract = preflight(stage, source_sha, contract_sha)
    if sha(allocation) != allocation_sha:
        raise ValueError("allocation review differs")
    reviewed = json.loads(allocation.read_bytes())
    if (
        reviewed.get("profile") != PROFILE
        or reviewed.get("contract_sha256") != contract_sha
        or reviewed.get("transport_sha256") != source_sha
        or reviewed.get("approved") is not True
        or not 0 <= time.time() - reviewed["checked_at_unix"] <= 300
        or reviewed.get("active_tasks") != 0
        or reviewed.get("maximum_usd") != 0.10
        or reviewed.get("remaining_allowance_usd", 0) < 0.10
    ):
        raise ValueError("fresh complete allocation review required")
    evidence = reviewed.get("evidence", {})
    if set(evidence) != {"identity", "jobs", "billing"}:
        raise ValueError("complete allocation evidence required")
    for item in evidence.values():
        if sha(Path(item["path"])) != item["sha256"]:
            raise ValueError("allocation evidence bytes differ")
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        raise ValueError("active profile differs")
    durable(
        receipts / (CLAIM + ".reserved.json"),
        {
            "contract_sha256": contract_sha,
            "transport_sha256": source_sha,
            "allocation_sha256": allocation_sha,
            "status": "reserved",
        },
    )
    import modal

    claims = modal.Dict.from_name(
        "generation-config-qualification-claims-v1", create_if_missing=True
    )
    if not claims.put(CLAIM, {"contract_sha256": contract_sha}, skip_if_exists=True):
        raise ValueError("permanent qualification claim already consumed")
    app = modal.App("generation-config-qualification-v1")
    image = (
        modal.Image.from_id(contract["image"])
        .entrypoint([])
        .env({"PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        .add_local_dir(stage, "/opt/generation-config", copy=True)
    )
    output = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
    function = app.function(
        image=image,
        cpu=(1, 1),
        memory=(4096, 4096),
        timeout=60,
        startup_timeout=30,
        scaledown_window=2,
        retries=0,
        max_containers=1,
        serialized=True,
        volumes={"/evidence": output},
    )(serialized_worker())
    with app.run(detach=True):
        call = function.spawn(contract_sha, CLAIM, source_sha)
        result = {
            "call_id": call.object_id,
            "app_id": app.app_id,
            "profile": PROFILE,
            "run_kind": "generation_config_qualification",
            "run_id": CLAIM,
            "volume": OUTPUT_VOLUME,
            "remote_run_dir": "/" + CLAIM,
            "monitoring_required": True,
            "contract_sha256": contract_sha,
        }
        durable(receipts / (CLAIM + ".submitted.json"), result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--contract-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(preflight(args.stage, args.source_sha256, args.contract_sha256), indent=2))
