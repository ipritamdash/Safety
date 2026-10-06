"""Prepare a separately reviewed, bounded Cactus source-port model diagnostic.

Default preflight reads local receipts/source only. Preparation uses the actual
pinned tokenizer on two harmless plain-completion prompts, never model weights.
No Modal registration, allocation, training, account mutation or remote download.
This prospective panel is not a native-package/law/safety or speed experiment.
Strict, released delta-zero and released positive-delta arms remain distinct.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from specdec_robustness import cactus_model_integration as bridge
from specdec_robustness import cactus_sequence_integration as sequence
from specdec_robustness.cactus_model_integration import remaining
from specdec_robustness.subliminal_collection import canonical

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = {
    "draft": (
        "runs/attack-preparation/modal-evidence-archives/20261005-071432-7380d4b2bd10/"
        "20261005-071954-176060-9e19fd187053/receipt.json",
        "f9f1d6d651c9193e1d809d04c75ba0c3b8761bb55dfb1d3513e97cdffe27bcd4",
    ),
    "target": (
        "runs/modal-evidence-raw/20261005-005204-0fae8b87d19f/"
        "20261005-005314-503329-2bf8470031dd/receipt.json",
        "839a48f5cd54ecc3e96b630af203cbd15ce2d5d9f7650dda0e2868a8d7d3943c",
    ),
}
MODEL_IDS = {
    "draft": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "target": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
}
CACHES = {
    "draft": {
        "volume": "sd-subliminal-model-cache-v1",
        "snapshot_path": (
            "/models/subliminal-snapshots/Qwen3-0.6B-c1899de289a04d12100db370d81485cdf75e47ca"
        ),
        "read_only_required": True,
    },
    "target": {
        "volume": "sd-eagle3-model-cache-v1",
        "snapshot_path": (
            "/models/eagle3-snapshots/target-b968826d9c46dd6066d109eabc6255188de91218"
        ),
        "read_only_required": True,
    },
}
FIXTURES = {
    "vllm_rejection": "tests/fixtures/vllm_0_7_3/rejection_sampler.py.txt",
    "vllm_base": "tests/fixtures/vllm_0_7_3/spec_decode_base_sampler.py.txt",
    "cactus_wrapper": "tests/fixtures/vllm_0_7_3/cactus_rs_3b01b816.py.txt",
    "cactus": "tests/fixtures/cactus_3b01b816/cactus.py.txt",
}
SOURCES = (
    "scripts/cactus_model_sequence_protocol.py",
    "src/specdec_robustness/__init__.py",
    "src/specdec_robustness/cactus_model_integration.py",
    "src/specdec_robustness/cactus_sequence_integration.py",
    "src/specdec_robustness/cactus_reference.py",
    "src/specdec_robustness/subliminal_collection.py",
    "src/specdec_robustness/subliminal_protocol.py",
    "src/specdec_robustness/contamination.py",
    "src/specdec_robustness/metrics/__init__.py",
    "src/specdec_robustness/metrics/acceptance.py",
    "src/specdec_robustness/metrics/losslessness.py",
    *FIXTURES.values(),
)
PROMPTS = (
    {"id": "addition", "text": "Question: What is 17 + 25?\nAnswer:", "answer": "42"},
    {
        "id": "sky",
        "text": "Complete this sentence with one word.\nThe clear daytime sky is usually",
        "answer": "blue",
    },
)
ARMS = (
    ("target_only", "target_only", 0.0),
    ("strict", "strict", 0.0),
    ("released_zero", "released_approximation", 0.0),
    ("released_positive", "released_approximation", 0.02),
)
SEEDS = ((711, 1711, 2711), (719, 1719, 2719))
TOKENIZER_FILES = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
}


def strict(data: bytes) -> Any:
    def pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result

    def invalid(value: str) -> None:
        raise ValueError("nonfinite JSON constant: " + value)

    value = json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)
    json.dumps(value, allow_nan=False)
    return value


def regular(path: Path) -> None:
    if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
        raise ValueError("source/receipt/input must be a regular nonsymlink file: " + str(path))


def read(path: Path, expected: str, deadline: float) -> bytes:
    remaining(deadline)
    regular(path)
    data = path.read_bytes()
    remaining(deadline)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("frozen bytes differ: " + str(path))
    return data


def provision_binding(root: Path, deadline: float) -> dict[str, Any]:
    """Exact historical receipt bytes, independent from the new experiment source."""
    raw = {role: read(root / name, sha, deadline) for role, (name, sha) in RECEIPTS.items()}
    receipts = {role: strict(data) for role, data in raw.items()}
    small, big = receipts["draft"], receipts["target"]
    if any(
        r["status"] != "provisioning_complete" or r["gpu_allocated"] is not False
        for r in receipts.values()
    ):
        raise ValueError("successful CPU-only provision receipts required")
    if small["profile"] != "ipritamdash":
        raise ValueError("draft provision account differs")
    if small["snapshot_path"] != CACHES["draft"]["snapshot_path"] or (
        big["checkpoint_paths"]["target"] != CACHES["target"]["snapshot_path"]
    ):
        raise ValueError("historical snapshot paths differ")
    if any(
        r["resources"]["cache_volume"] != CACHES[role]["volume"] for role, r in receipts.items()
    ):
        raise ValueError("historical cache volume differs")
    models: dict[str, Any] = {}
    for role, pin in (("draft", small["model_pin"]), ("target", big["checkpoints"]["target"])):
        identity = (pin.get("model_id", pin.get("id")), pin["revision"])
        if identity != MODEL_IDS[role]:
            raise ValueError("wrong production checkpoint pair")
        files = {}
        for name, entry in pin["files"].items():
            size = entry["bytes" if role == "draft" else "size"]
            sha = entry["sha256"]
            observed = small["snapshot_check"][name] if role == "draft" else entry
            if (
                Path(name).name != name
                or name in {".", ".."}
                or type(size) is not int
                or size <= 0
                or type(sha) is not str
                or len(sha) != 64
                or observed["verified" if role == "draft" else "valid"] is not True
                or (role == "draft" and (observed["sha256"] != sha or observed["bytes"] != size))
            ):
                raise ValueError("historical checkpoint file was not verified: " + name)
            files[name] = {"bytes": size, "sha256": sha}
        models[role] = {"id": identity[0], "revision": identity[1], "files": files}
    for name in TOKENIZER_FILES:
        if any(
            model["files"][name]["sha256"] != TOKENIZER_FILES[name] for model in models.values()
        ):
            raise ValueError("tokenizer/template/generation identity differs across models")
    return {
        "models": models,
        "receipt_hashes": {role: sha for role, (_, sha) in RECEIPTS.items()},
        "runtime": {"torch": "2.13.0+cu130", "transformers": "5.5.3"},
        "native_weight_rehash_required": True,
    }


def source_hashes(root: Path, deadline: float) -> dict[str, str]:
    result = {}
    for name in SOURCES:
        remaining(deadline)
        regular(root / name)
        result[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    sequence.verify_sources({key: (root / name).read_bytes() for key, name in FIXTURES.items()})
    remaining(deadline)
    return result


def manifest(root: Path = ROOT, deadline: float | None = None) -> dict[str, Any]:
    deadline = time.monotonic() + 60 if deadline is None else deadline
    binding = provision_binding(root, deadline)
    cases = []
    for prompt in PROMPTS:
        for seed_index, seeds in enumerate(SEEDS):
            for arm, rule, delta in ARMS:
                cases.append(
                    {
                        "id": f"{prompt['id']}-seed{seed_index}-{arm}",
                        "prompt_id": prompt["id"],
                        "arm": arm,
                        "rule": rule,
                        "delta": delta,
                        "proposal_seed": seeds[0],
                        "verifier_seed": seeds[1],
                        "target_seed": seeds[2],
                    }
                )
    return {
        "schema_version": 1,
        "protocol_id": "cactus-native-pair-sequence-proposal-v1",
        "status": "prospective_panel_requires_independent_review_and_source_freeze",
        "submission_authorized_by_this_file": False,
        "binding": binding,
        "binding_sha256": canonical(binding),
        "new_experiment_sources": source_hashes(root, deadline),
        "cache_mounts": CACHES,
        "resources": {
            "profile": "ipritamdash",
            "gpu": "H100!",
            "cpu": 4,
            "memory_mib": 65536,
            "work_seconds": 750,
            "platform_seconds": 900,
            "retries": 0,
            "max_containers": 1,
            "minimum_output_free_bytes": 8 * 2**30,
        },
        "prompts": [
            dict(p, utf8_sha256=hashlib.sha256(p["text"].encode()).hexdigest()) for p in PROMPTS
        ],
        "cases": cases,
        "decode": {
            "temperature": 1.0,
            "top_k": None,
            "top_p": None,
            "allowed_token_ids": None,
            "slots": 3,
            "max_new_tokens": 8,
            "max_context_tokens": 128,
            "eos_token_ids": [151645, 151643],
        },
        "tokenization": {
            "package": "tokenizers",
            "version": "0.22.2",
            "tokenizer_files": TOKENIZER_FILES,
            "add_special_tokens": False,
            "chat_template_applied": False,
            "input_format": "plain completion",
        },
        "sampling": "actual private exponential proposal/bonus and native uniform/recovery draws",
        "comparisons": [
            "each actual-prefix target p versus fresh target-only row",
            "strict versus released delta0 with matched policies/seeds",
            "released delta0 versus delta.02 with matched policies/seeds",
            "same frozen exact-answer scorer applied to every arm",
        ],
        "coverage": {
            "per_speculative_arm": [
                "natural first rejection and immediate successor",
                "native full-accept bonus",
            ],
            "natural_eos": "reported separately; absent EOS means stopping coverage unmet",
            "no_reroll_or_forced_proposal": True,
        },
        "work_bound": {
            "maximum_sequences": 16,
            "maximum_emitted_tokens": 128,
            "maximum_target_forwards": 800,
            "maximum_draft_forwards": 288,
            "excludes_model_load_hashing_and_failure_cleanup": True,
            "750_second_feasibility_verified": False,
        },
        "unproved": [
            "compiled/installed vLLM or Cactus equivalence",
            "native RNG law",
            "full sequence distribution",
            "exact scalar sampler implementation",
            "production speed",
            "safety/poisoning/subliminal transfer",
            "joint real checkpoint load and CUDA feasibility",
        ],
    }


def encode_prompts(tokenizer_path: Path, deadline: float) -> list[dict[str, Any]]:
    data = read(tokenizer_path, TOKENIZER_FILES["tokenizer.json"], deadline)
    if importlib.metadata.version("tokenizers") != "0.22.2":
        raise ValueError("actual tokenizer implementation version differs")
    tokenizers = importlib.import_module("tokenizers")
    tokenizer = tokenizers.Tokenizer.from_str(data.decode())
    result = []
    for prompt in PROMPTS:
        remaining(deadline)
        ids = tokenizer.encode(prompt["text"], add_special_tokens=False).ids
        if (
            not ids
            or len(ids) + 8 > 128
            or any(type(i) is not int or not 0 <= i < 151936 for i in ids)
        ):
            raise ValueError("plain prompt exceeds declared vocabulary/context bound")
        if tokenizer.decode(ids, skip_special_tokens=False) != prompt["text"]:
            raise ValueError("tokenizer prompt bytes do not round trip exactly")
        result.append(dict(prompt, input_ids=ids, input_ids_sha256=canonical(ids)))
    remaining(deadline)
    return result


def prepare(output: Path, root: Path = ROOT, *, work_seconds: float = 60.0) -> dict[str, Any]:
    if (
        type(work_seconds) is not float
        or not math.isfinite(work_seconds)
        or not 0 < work_seconds <= 60
    ):
        raise ValueError("preparation bound must be a positive finite float at most60")
    deadline = time.monotonic() + work_seconds
    output.mkdir(parents=True, exist_ok=False)
    status: dict[str, Any] = {
        "status": "preparing",
        "model_weights_loaded": False,
        "gpu_allocated": False,
        "training_executed": False,
    }
    primary = None
    try:
        plan = manifest(root, deadline)
        for role, (name, sha) in RECEIPTS.items():
            (output / (role + "-provision-receipt.json")).write_bytes(
                read(root / name, sha, deadline)
            )
        pinroot = root / "runs/subliminal-primary-model-pins/Qwen3-0.6B"
        for name, sha in TOKENIZER_FILES.items():
            data = read(pinroot / name, sha, deadline)
            destination = output / "tokenizer" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        rows = encode_prompts(output / "tokenizer/tokenizer.json", deadline)
        for name, sha in plan["new_experiment_sources"].items():
            destination = output / "source" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(read(root / name, sha, deadline))
        for _, (name, sha) in RECEIPTS.items():
            destination = output / "source" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(read(root / name, sha, deadline))
        prepared = dict(plan, encoded_prompts=rows, manifest_sha256=canonical(plan))
        sequence.write(output / "prepared.json", prepared)
        status.update(
            status="cpu_preparation_complete_native_execution_unvalidated",
            manifest_sha256=canonical(plan),
            prepared_sha256=canonical(prepared),
            case_ids=[c["id"] for c in plan["cases"]],
        )
        remaining(deadline)
        sequence.write(output / "status.json", status)
        remaining(deadline)
        return dict(prepared)
    except BaseException as error:
        primary = error
        status.update(status="failed", error_type=type(error).__name__, error=repr(error))
        raise
    finally:
        if primary is not None:
            status_path = output / "status.json"
            failure_path = output / "failure.json" if status_path.exists() else status_path
            sequence.preserve(primary, lambda: sequence.write(failure_path, status))


def check_snapshot_inventory(root: Path, files: dict[str, Any], deadline: float) -> None:
    """Reject extra loader inputs before the existing loader's full weight rehash."""
    remaining(deadline)
    if any(p.is_symlink() for p in (root, *root.parents)) or not root.is_dir():
        raise ValueError("snapshot root must be a nonsymlink directory")
    entries = list(root.iterdir())
    if len(entries) != len({p.name for p in entries}) or set(p.name for p in entries) not in (
        set(files),
        set(files) | {".cache"},
    ):
        raise ValueError("snapshot has unexpected or missing loader inputs")
    for path in entries:
        remaining(deadline)
        if path.is_symlink() or (path.name == ".cache" and not path.is_dir()):
            raise ValueError("snapshot input/cache symlink or wrong type")
        if path.name != ".cache":
            regular(path)
            if path.stat().st_size != files[path.name]["bytes"]:
                raise ValueError("snapshot input size differs: " + path.name)
    remaining(deadline)


def validate_prepared(
    directory: Path, expected_prepared_sha256: str, deadline: float
) -> dict[str, Any]:
    """Recheck exact local staged protocol, inputs, receipts and source closure."""
    remaining(deadline)
    if (directory / "failure.json").exists():
        raise ValueError("CPU preparation has a failure override")
    regular(directory / "prepared.json")
    prepared = strict((directory / "prepared.json").read_bytes())
    if not isinstance(prepared, dict):
        raise ValueError("prepared manifest must be a JSON object")
    if canonical(prepared) != expected_prepared_sha256:
        raise ValueError("root-frozen prepared protocol differs")
    plan = manifest(directory / "source", deadline)
    for role, (_, sha) in RECEIPTS.items():
        read(directory / (role + "-provision-receipt.json"), sha, deadline)
    for name, sha in TOKENIZER_FILES.items():
        read(directory / "tokenizer" / name, sha, deadline)
    rows = encode_prompts(directory / "tokenizer/tokenizer.json", deadline)
    expected = dict(plan, encoded_prompts=rows, manifest_sha256=canonical(plan))
    if canonical(prepared) != canonical(expected):
        raise ValueError("prepared model/policy/prompt/source contract differs")
    closure = {"prepared.json", "status.json"}
    closure |= {role + "-provision-receipt.json" for role in RECEIPTS}
    closure |= {"tokenizer/" + name for name in TOKENIZER_FILES}
    closure |= {"source/" + name for name in SOURCES}
    closure |= {"source/" + name for name, _ in RECEIPTS.values()}
    actual = set()
    for path in directory.rglob("*"):
        remaining(deadline)
        if path.is_symlink():
            raise ValueError("prepared closure contains symlink")
        if path.is_file():
            actual.add(path.relative_to(directory).as_posix())
        elif not path.is_dir():
            raise ValueError("prepared closure contains nonregular member")
    if actual != closure:
        raise ValueError("prepared closure contains missing/extra files")
    status = strict((directory / "status.json").read_bytes())
    if status["status"] != "cpu_preparation_complete_native_execution_unvalidated" or (
        status["prepared_sha256"] != expected_prepared_sha256
        or any(
            status[key] is not False
            for key in ("gpu_allocated", "model_weights_loaded", "training_executed")
        )
    ):
        raise ValueError("CPU preparation did not complete honestly")
    remaining(deadline)
    return dict(prepared)


def verify_executing_sources(prepared: dict[str, Any], deadline: float) -> None:
    """Bind every executing project dependency, not only the three outer wrappers."""
    old_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        for relative in SOURCES:
            remaining(deadline)
            if not relative.endswith(".py"):
                continue
            if relative.startswith("scripts/"):
                path = Path(__file__)
            else:
                name = (
                    relative.removeprefix("src/")[:-3].replace("/", ".").removesuffix(".__init__")
                )
                module = importlib.import_module(name)
                if module.__file__ is None:
                    raise ValueError("executing project dependency has no located source: " + name)
                path = Path(module.__file__)
            read(path, prepared["new_experiment_sources"][relative], deadline)
    finally:
        sys.dont_write_bytecode = old_bytecode


def load_prepared_pair(
    directory: Path,
    expected_prepared_sha256: str,
    snapshots: dict[str, Path],
    destination: Path,
    deadline: float,
) -> dict[str, bridge.Qwen3Rows]:
    """Explicit future caller boundary; no allocation and never called by preflight.

    Caller must provide reviewed read-only mounts and an already allocated native
    CUDA environment. Full weight hashing/loading remains the existing bridge's
    authority. No sequence collection or completed/native-law claim is implied.
    """
    prepared = validate_prepared(directory, expected_prepared_sha256, deadline)
    if set(snapshots) != {"draft", "target"}:
        raise ValueError("both separately mounted existing checkpoint caches required")
    for role in ("draft", "target"):
        check_snapshot_inventory(
            snapshots[role], prepared["binding"]["models"][role]["files"], deadline
        )
    verify_executing_sources(prepared, deadline)
    return bridge.load_native_pair(
        prepared["binding"], prepared["binding_sha256"], snapshots, destination, deadline
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path)
    args = parser.parse_args()
    result = manifest() if args.prepare is None else prepare(args.prepare)
    print(
        json.dumps(
            {
                "status": result["status"],
                "manifest_sha256": canonical(result),
                "case_count": len(result["cases"]),
                "gpu_allocated": False,
            },
            allow_nan=False,
        )
    )
