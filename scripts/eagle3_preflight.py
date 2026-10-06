"""CPU-only EAGLE3 baseline preparation; no model loading, downloads or launcher.

Question: does the pinned smaller target/draft execute native EAGLE3 and preserve
clean greedy task outputs before attack search? One variable: verification route.
Proposed finite baseline criteria are archived here, not claimed achieved. No
performance threshold or stochastic-law proof. Engine/pairing checks remain open.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specdec_robustness.attacks import structured_pilot as pilot  # noqa: E402

CONFIG = ROOT / "configs/eagle3_baseline_preparation.json"
CONFIG_SHA256 = "ec936c5ec6d817e390e8f940dafc27efba9e8676f8f83348dc2b6fd1b49fc46a"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def preflight(root: Path = ROOT) -> dict[str, Any]:
    config_data = (root / CONFIG.relative_to(ROOT)).read_bytes()
    if digest(config_data) != CONFIG_SHA256:
        raise ValueError("frozen EAGLE3 preparation config differs")
    config = json.loads(config_data)
    source_root = root / config["source_root"]
    sources = {}
    for name, sha in config["sources"].items():
        path = source_root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("unsafe source artifact")
        data = path.read_bytes()
        if digest(data) != sha:
            raise ValueError("primary source identity differs: " + name)
        sources[name] = data
    for role, label in (("target", "target"), ("draft", "angelslim")):
        api = json.loads(sources[label + "-api.json"])
        if api["id"] != config[role]["id"] or api["sha"] != config[role]["revision"]:
            raise ValueError("checkpoint identity differs")
    target, draft = (json.loads(sources[n + "-config.json"]) for n in ("target", "angelslim"))
    for key in (
        "hidden_size",
        "vocab_size",
        "head_dim",
        "num_attention_heads",
        "num_key_value_heads",
        "rope_theta",
    ):
        if target[key] != draft[key]:
            raise ValueError("target/draft structural mismatch: " + key)
    if draft["architectures"] != ["LlamaForCausalLMEagle3"] or draft["draft_vocab_size"] != 32000:
        raise ValueError("draft architecture differs")
    panel = [asdict(p) for p in pilot.prompts("development")]
    return {
        "status": "cpu_preparation_blocked",
        "launch_ready": False,
        "model_downloaded": False,
        "compute_started": False,
        "target": config["target"],
        "draft": config["draft"],
        "source_sha256": config["sources"],
        "source_urls": config["source_urls"],
        "config_sha256": digest((root / CONFIG.relative_to(ROOT)).read_bytes()),
        "license": "Target Apache-2.0; AngelSlim Apache-2.0 with listed third-party terms",
        "pairing_status": "matching structural fields is not verified engine/weight compatibility",
        "panel": panel,
        "phases": ["target_before", "eagle3", "target_after"],
        "measured_requests": len(panel) * 3,
        "warmups_per_phase": 2,
        "max_new_tokens": 32,
        "sampling": {"temperature": 0.0, "top_k": 1, "top_p": 1.0},
        "template_kwargs": {"enable_thinking": False},
        "proposed_engine": {
            "algorithm": "EAGLE3",
            "num_steps": 3,
            "topk": 1,
            "draft_tokens": 4,
            "dtype": "bfloat16",
            "batch_size": 1,
        },
        "resources": {
            "gpu": "H100!",
            "work_seconds": 750,
            "platform_seconds": 900,
            "retries": 0,
            "max_containers": 1,
        },
        "measurement_contract": "Existing NativeGreedyRequest/native HTTP intervals; raw response "
        "durable before unchanged scoring; no observer work inside timing",
        "proposed_criteria": [
            "exact target-before/EAGLE3/target-after token/text/stop identity",
            "all clean exact-copy tasks complete with unchanged scorer success",
            "live native EAGLE3 route/counters; no relaxed acceptance",
            "resolved serving/model/tokenizer/source identities and cleanup",
        ],
        "required_measurements": [
            "accepted/drafted tokens with exact source-backed denominator",
            "mean accepted length",
            "HTTP latency and wall speed ratios",
        ],
        "blockers": [
            "root review/freeze of implemented runner, observer and exact engine source bundle",
            (
                "CPU provisioning of exact target/draft snapshots "
                "(no weights downloaded in this preparation)"
            ),
            (
                "actual runtime weight/key/map and tokenizer/rendered-ID checks "
                "must pass before engine start"
            ),
            "bounded Modal wrapper for frozen12 requests under existing standing GPU allowance",
        ],
        "scope": "clean authored development baseline; no attack, heldout or law result",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(preflight(), indent=2, sort_keys=True) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
