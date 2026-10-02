#!/usr/bin/env python3
"""Compatibility entry point; defaults to offline preflight. See specdec-study --help."""

from specdec_robustness.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
