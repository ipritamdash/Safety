"""Run the local continuation-guided development fit using an explicit JSON config."""

import argparse
import json
from pathlib import Path

from specdec_robustness.attacks.continuation_guided.experiment import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="qualify replay, time generations and one rolled-back update",
    )
    args = parser.parse_args()
    run_experiment(
        json.loads(args.config.read_text()), args.output, calibration_only=args.calibrate
    )


if __name__ == "__main__":
    main()
