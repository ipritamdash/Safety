"""Fetch the exact SSD source used by the continuation experiment; no models or jobs."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from specdec_robustness.attacks.continuation_guided.native import SOURCE_REVISION, SOURCE_SHA256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/continuation-guided/upstream/speculative_safeDecoding.py"),
    )
    args = parser.parse_args()
    url = f"https://raw.githubusercontent.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding/{SOURCE_REVISION}/utils/speculative_safeDecoding.py"
    with urlopen(url, timeout=30) as response:
        content = response.read(1_000_001)
    if hashlib.sha256(content).hexdigest() != SOURCE_SHA256:
        raise ValueError("download differs from reviewed SSD source; nothing was installed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial")
    temporary.write_bytes(content)
    temporary.replace(args.output)
    print(f"{args.output}: sha256:{SOURCE_SHA256}")


if __name__ == "__main__":
    main()
