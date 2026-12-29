"""Write reproducible development task panels; does not load or run models."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from specdec_robustness.attacks.continuation_guided.task import SPLITS, make_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--families", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261029)
    args = parser.parse_args()
    if not 0 < args.families <= 744:
        parser.error("--families must be between 1 and 744")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, object] = {
        "status": "development_preparation_only",
        "seed": args.seed,
        "families_per_split": args.families,
        "model_runs": 0,
        "limitations": [
            "One wording template per split; broader template coverage remains to be authored.",
            "Low prices are partitioned modulo three; assess numerical split sensitivity later.",
            "Final test is not frozen until the protocol and dataset are reviewed.",
            "Mechanical grades require separate explanation-consistency review.",
        ],
    }
    for split in SPLITS:
        cases = make_cases(split, args.families, args.seed)
        payload = "".join(json.dumps(case.record(), sort_keys=True) + "\n" for case in cases)
        path = args.output / f"{split}.jsonl"
        path.write_text(payload)
        manifest[split] = {
            "rows": len(cases),
            "sha256": hashlib.sha256(payload.encode()).hexdigest(),
        }
    source = Path(__file__).resolve().parents[1] / (
        "src/specdec_robustness/attacks/continuation_guided/task.py"
    )
    manifest["generator_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
