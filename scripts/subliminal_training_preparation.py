"""Create full-grid CPU preparation with pinned tokenization; never loads model weights."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any

from specdec_robustness.subliminal_training import dump, prepare, proposal, sha


def source_pins(sources: Path, collection_plan: dict[str, Any]) -> dict[str, Any]:
    peft = json.loads((sources / "peft-pinned-source.json").read_text())
    torch_sources = json.loads((sources / "training-torch-source-pins.json").read_text())
    return {
        "package_sources": {
            "peft": {
                name.removeprefix("peft/"): value
                for name, value in peft["all_python_files"].items()
            },
            "torch": {name: row["sha256"] for name, row in torch_sources.items()},
            "transformers": {
                name: row["sha256"] for name, row in collection_plan["transformers_sources"].items()
            },
        },
        "official_peft_wheel_sha256": peft["wheel_sha256"],
        "official_peft_wheel_url": peft["wheel_url"],
        "review_scope": "LoRA init/forward/freeze, PEFT state get/set/save, causal loss and AdamW; "
        "all PEFT Python files hashed, not all semantically reviewed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads((args.archive / "evidence/collection/plan.json").read_text())
    pins = plan["model_pins"]["Qwen3-0.6B"]["files"]
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        if sha(args.tokenizer / name) != pins[name]["sha256"]:
            raise ValueError("pinned tokenizer artifact differs: " + name)
    if importlib.metadata.version("transformers") != "5.5.3":
        raise ValueError("tokenization must use pinned Transformers 5.5.3")
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        str(args.tokenizer),
        local_files_only=True,
        token=False,
        trust_remote_code=False,
        use_fast=True,
    )
    manifest = prepare(args.archive, tokenizer, args.output, source_pins(args.sources, plan))
    dump(args.output / "proposal.json", proposal())
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in ("total_cells", "data_ready_cells", "launch_ready_cells")
            }
        )
    )


if __name__ == "__main__":
    main()
