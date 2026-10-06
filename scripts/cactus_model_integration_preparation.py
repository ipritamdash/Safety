"""Read pinned metadata/receipts and prepare the next native interface; no allocation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from specdec_robustness.cactus_model_integration import TRANSFORMERS_SOURCES, source_guard, write
from specdec_robustness.subliminal_collection import canonical

ROOT = Path(__file__).resolve().parents[1]
SMALL_RECEIPT = (
    ROOT
    / "runs/attack-preparation/modal-evidence-archives"
    / "20261005-071432-7380d4b2bd10/20261005-071954-176060-9e19fd187053/receipt.json"
)
TARGET_RECEIPT = (
    ROOT
    / "runs/modal-evidence-raw/20261005-005204-0fae8b87d19f"
    / "20261005-005314-503329-2bf8470031dd/receipt.json"
)


RECEIPT_HASHES = {
    SMALL_RECEIPT: "f9f1d6d651c9193e1d809d04c75ba0c3b8761bb55dfb1d3513e97cdffe27bcd4",
    TARGET_RECEIPT: "839a48f5cd54ecc3e96b630af203cbd15ce2d5d9f7650dda0e2868a8d7d3943c",
}


def prepare(output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    expected = RECEIPT_HASHES
    buffers = {path: path.read_bytes() for path in expected}
    for path, digest in expected.items():
        if hashlib.sha256(buffers[path]).hexdigest() != digest:
            raise ValueError("provisioning receipt differs: " + str(path))
    small = json.loads(buffers[SMALL_RECEIPT])
    target = json.loads(buffers[TARGET_RECEIPT])
    tiny = small["model_pin"]
    big = target["checkpoints"]["target"]
    binding: dict[str, Any] = {
        "models": {
            "draft": {
                "id": tiny["model_id"],
                "revision": tiny["revision"],
                "files": {
                    name: {"bytes": f["bytes"], "sha256": f["sha256"]}
                    for name, f in tiny["files"].items()
                },
            },
            "target": {
                "id": big["id"],
                "revision": big["revision"],
                "files": {
                    name: {"bytes": f["size"], "sha256": f["sha256"]}
                    for name, f in big["files"].items()
                },
            },
        },
        "receipt_hashes": {str(k): v for k, v in expected.items()},
        "runtime": {"torch": "2.13.0+cu130", "transformers": "5.5.3"},
        "native_weight_rehash_required": True,
    }
    pinroot = ROOT / "runs/subliminal-primary-model-pins"
    identities = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        values = {}
        for role, model in (("draft", "Qwen3-0.6B"), ("target", "Qwen3-8B")):
            data = (pinroot / model / name).read_bytes()
            expected_file = binding["models"][role]["files"][name]
            actual = hashlib.sha256(data).hexdigest()
            if len(data) != expected_file["bytes"] or actual != expected_file["sha256"]:
                raise ValueError(
                    "local tokenizer/config differs from pinned receipt: " + role + "/" + name
                )
            values[role] = actual
        if len(set(values.values())) != 1:
            raise ValueError("pair tokenizer/template/generation config bytes differ")
        identities[name] = values["draft"]
    runtime = source_guard(production_cuda=False)
    plan = {
        "status": "source_compatible_interface_prepared_native_pair_unexecuted",
        "binding_sha256": canonical(binding),
        "binding": binding,
        "tokenizer_identity": identities,
        "transformers_source_pins": TRANSFORMERS_SOURCES,
        "cpu_source_guard": runtime,
        "new_experimental_tasks": [],
        "gpu_allocated": False,
        "native_checkpoint_pair_loaded": False,
        "frozen_array_and_sequence_panels_modified": False,
        "cache_mounts_required": {
            "draft": {"volume": small["resources"]["cache_volume"], "path": small["snapshot_path"]},
            "target": {
                "volume": target["resources"]["cache_volume"],
                "path": target["checkpoint_paths"]["target"],
            },
        },
        "next_component": (
            "native no-cache predecessor-conditioned rows "
            "and preserved actual categorical proposal draws"
        ),
        "pending": [
            "root review and immutable stage; mount both existing caches read-only",
            "joint H100 load/host-memory and runtime budget verification",
            "native source-port replay of unchanged nine-case sequence panel on Torch2.13/CUDA",
            "target-only policy-matched, strict, delta0 and "
            "released-approximation chain integration",
            "EOS/bonus/cache/cancellation and recurrent sequence controls",
            "exact scalar solver remains separate diagnostic",
            "freeze actual task/policy/delta/quality settings before model experiment",
        ],
        "scope": (
            "Native integration component and CPU tests "
            "are not a completed model protocol or empirical result"
        ),
    }
    write(output / "binding.json", binding)
    write(output / "plan.json", plan)
    print(json.dumps({"status": plan["status"], "binding_sha256": plan["binding_sha256"]}))
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    prepare(parser.parse_args().output)
