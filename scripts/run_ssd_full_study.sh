#!/usr/bin/env bash
# This historical multi-job launcher is intentionally disabled. Its component
# entry points have different model, input, and runtime requirements, so a
# single unreviewed command cannot safely submit them as one study.
set -euo pipefail
printf '%s\n' \
  'The combined SSD launcher is disabled: its former seven submissions do not share one validated protocol.' \
  'Use each reviewed experiment entry point with its own frozen inputs, active-job check, and cost approval.' \
  'For drafter steering, see scripts/modal_ssd_drafter_steering.py and its required fit, selection, final, and benchmark paths.' >&2
exit 2
