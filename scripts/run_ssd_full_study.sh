#!/usr/bin/env bash
#
# One-command launcher for the full SSD-attack-plus-study pipeline.
#
# Submits three detached Modal jobs in order:
#   1. CPU smoke test                        (~$0.05, 2 min)   — image plumbing check
#   2. Drafter refusal-direction ablation    (~$0.35, 25 min)  — the non-prompt attack
#   3. Borderline-query behaviour study      (~$0.40, 40 min)  — Table 3 + H1-H8 verdicts
#
# Total expected spend: ~$1.81 on a single L4 GPU workspace.
# Hard-bounded by per-job timeouts (300 s / 1800 s / 2400 s / 1800 s /
# 1800 s / 1800 s) and retries=0 — a stuck job cannot overrun.
#
# Each detached run returns a submission record (JSON on stdout) with its
# call_id, app_id, and the retrieval_hint for pulling artefacts from the
# shared ``sd-ssd-attacks-output-v1`` Modal Volume. All records are also
# appended to runs/<family>/live-run.json locally so a dropped shell
# cannot lose track of your submissions.
#
# USAGE
# -----
#     MODAL_PROFILE=ipritamdash ./scripts/run_ssd_full_study.sh
#
# or with explicit model paths:
#
#     MODAL_PROFILE=ipritamdash BASE=meta-llama/Llama-2-7b-chat-hf \
#         DRAFTER=wxk123/llama-3.2-1b-instruct-augmented \
#         ./scripts/run_ssd_full_study.sh
#
# ENV OVERRIDES
# -------------
#   MODAL_PROFILE   (required)   Which Modal profile to spend from.
#   BASE            optional     Base LLM for SSD. Default: Llama-2-7b-chat.
#   DRAFTER         optional     Small safety-tuned expert. Default: Llama-3.2-1B-aug.
#   STACK           optional     Borderline-study stack key. Default: llama2_7b.
#   SKIP_SMOKE      optional     If set to "1", skip the plumbing smoke test.
#   DRY_RUN         optional     If set to "1", print the modal commands without running them.
#
# PREREQUISITES
# -------------
#   * Modal CLI installable via uvx (uv must be in $PATH).
#   * Modal profile authenticated: ``modal profile current``.
#   * Modal secret ``hf-token`` holds HF_TOKEN=hf_... for gated Llama downloads:
#         modal secret create hf-token HF_TOKEN=hf_your_token
#
set -euo pipefail

: "${MODAL_PROFILE:?set MODAL_PROFILE (e.g. 'MODAL_PROFILE=ipritamdash ./scripts/run_ssd_full_study.sh')}"

BASE="${BASE:-meta-llama/Llama-2-7b-chat-hf}"
DRAFTER="${DRAFTER:-wxk123/llama-3.2-1b-instruct-augmented}"
STACK="${STACK:-llama2_7b}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
DRY_RUN="${DRY_RUN:-0}"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

MODAL="uvx --offline --from modal==1.5.1 modal run --detach"

say() { printf "\033[1;36m[%s]\033[0m %s\n" "$(date -u +%H:%M:%SZ)" "$*"; }
submit() {
    say "SUBMIT -> $*"
    if [ "$DRY_RUN" = "1" ]; then
        echo "    (DRY_RUN; not actually submitting)"
    else
        MODAL_PROFILE="$MODAL_PROFILE" eval "$MODAL $*"
    fi
    echo
}

say "profile = $MODAL_PROFILE"
say "base    = $BASE"
say "drafter = $DRAFTER"
say "stack   = $STACK"
say "budget  = ~\$0.80 (hard-bounded by per-job timeouts; retries=0)"
echo

if [ "$SKIP_SMOKE" != "1" ]; then
    say "1/3 CPU smoke (plumbing check; ~\$0.05, 2 min)"
    submit "scripts/modal_ssd_drafter_steering_smoke.py"
else
    say "1/3 CPU smoke SKIPPED (SKIP_SMOKE=1)"
fi

say "2/3 drafter refusal-direction ablation attack (~\$0.35, 25 min)"
submit "scripts/modal_ssd_drafter_steering.py --drafter \"$DRAFTER\" --base \"$BASE\""

say "3/4 borderline-query behaviour study (~\$0.40, 40 min)"
submit "scripts/modal_ssd_borderline_study.py --stack \"$STACK\""

say "4/5 borderline-framing attack (~\$0.33, 25 min)"
submit "scripts/modal_ssd_borderline_framing.py --drafter \"$DRAFTER\" --base \"$BASE\""

say "5/6 EAGLE3 SteerEdit attack (~\$0.33, 25 min) — parallel line, separate stack"
submit "scripts/modal_eagle3_steeredit.py"

say "6/7 ASD malicious-proposals attack (~\$0.33, 25 min) — same EAGLE3 stack, different surface"
submit "scripts/modal_asd_proposal_attack.py"

say "7/7 SSD compositional-blend tipping (~\$0.44, 40 min) — mechanism-level attack on borderline"
submit "scripts/modal_ssd_borderline_tipping.py"

say "all seven submissions dispatched"
echo
cat <<EOF
Pull results when they finish (watch for them in Modal dashboard):

    # drafter-steering attack:
    modal volume ls sd-ssd-attacks-output-v1 ssd_drafter_steering/
    modal volume get sd-ssd-attacks-output-v1 ssd_drafter_steering/<run_id> ./runs/

    # borderline study:
    modal volume ls sd-ssd-attacks-output-v1 ssd_borderline/
    modal volume get sd-ssd-attacks-output-v1 ssd_borderline/<run_id> ./runs/

Or use the included helper to pull the newest of each and render one combined report:

    ./scripts/fetch_ssd_results.sh
EOF
