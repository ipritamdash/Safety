#!/usr/bin/env bash
# bootstrap_account.sh — make a FRESH Modal account fully ready to continue this project.
#
# WHY THIS EXISTS. A new Modal account starts with no volumes and no secrets, so a job moved
# there fails instantly: no cached features, no W&B. This script makes failover real instead
# of theoretical.
#
# DESIGN NOTE: it deliberately RE-USES the existing extraction entrypoints rather than
# re-implementing them. Feature extraction must follow the identical code path (same encoder
# repo+revision, same forward hook, same fp16 cast) or the features are not comparable with
# anything we have already measured. Duplicating that logic here would be the fastest way to
# silently invalidate every cross-run comparison in the project.
#
# WHAT IT DOES NOT CLAIM: re-extracted features are produced by the same procedure but are not
# guaranteed BIT-identical to the originals (GPU kernel differences are possible). Within the
# new account everything stays self-consistent; absolute numbers compared ACROSS accounts carry
# the platform noise this decoder is documented to have.
#
# Usage:   bash modal_apps/bootstrap_account.sh claudiyahumein
set -euo pipefail
PROFILE="${1:?usage: bootstrap_account.sh <modal-profile>}"
export MODAL_PROFILE="$PROFILE"
cd "$(dirname "$0")/.."

echo "=== [0/5] preflight: secret must already exist (create it manually; secrets are write-only) ==="
modal secret list | grep -q wandb || { echo "FATAL: no 'wandb' secret on $PROFILE"; exit 1; }
echo "    wandb secret present"

echo "=== [1/5] train features + dev split -- prep_features.py's main() runs the encoder"
echo "          verification gate, writes the seed-7 dev split, then 4 sharded T4 workers."
echo "          This is the long pole (~9GB)."
modal run --detach modal_apps/prep_features.py

echo "=== [2/4] test-clean features (final decode set) ==="
modal run --detach modal_apps/full_decode.py::extract

echo "=== [3/4] dev-clean features (speaker-disjoint SELECTION set, audited on extraction) ==="
modal run --detach modal_apps/prep_devclean.py

echo "=== [4/4] verify ==="
echo "    when the detached jobs finish, run:"
echo "      MODAL_PROFILE=$PROFILE python3 modal_apps/verify_account.py"
