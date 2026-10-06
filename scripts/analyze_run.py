#!/usr/bin/env python3
"""Inspect saved requests; incomplete or synthetic data require explicit acknowledgement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from specdec_robustness.reporting import (
    compare_request_interaction,
    load_planned_units,
    load_request_records,
    summarize_requests,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument(
        "--metric", help="e.g. latency_s or score.success; omit for accounting only"
    )
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--report-missing", action="store_true")
    args = parser.parse_args()
    records = load_request_records(args.records, allow_incomplete=args.allow_incomplete)
    # Planned units with no recorded request must be counted, not silently absent.
    planned = load_planned_units(args.records)
    print(summarize_requests(records))
    if args.metric:
        result = compare_request_interaction(
            records,
            metric=args.metric,
            allow_synthetic=args.allow_synthetic,
            missing="report" if args.report_missing else "error",
            planned_units=planned or None,
        )
        print(json.dumps(result.to_dict(), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
