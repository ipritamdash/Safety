# shellcheck shell=bash
# Body shared by the Slurm templates. Sourced with the template's arguments: <env> <command...>.
#
# Slurm runs a copy of the batch script from its spool directory, so the repository is located
# through SLURM_SUBMIT_DIR: submit from the repository root.
set -euo pipefail

repo=${SLURM_SUBMIT_DIR:?not inside a Slurm job}
if [[ ! -f "$repo/cluster/env.sh" ]]; then
  echo "submit from the repository root (SLURM_SUBMIT_DIR=$repo)" >&2
  exit 2
fi
if (($# < 2)); then
  echo "usage: sbatch cluster/slurm/<gpu>.sbatch specforge|sglang|torch <command...>" >&2
  exit 2
fi
env_name=$1
shift

# shellcheck source=cluster/env.sh
source "$repo/cluster/env.sh"
venv=$(specdec_venv_path "$repo" "$env_name")
if [[ ! -f "$venv/specdec-env.json" ]]; then
  echo "environment not built: $venv. Run 'cluster/setup-env.sh $env_name' on a login node." >&2
  exit 2
fi
specdec_load_modules
# shellcheck disable=SC1091
source "$venv/bin/activate"

# Compute nodes have no internet: models and datasets must already be in the cache (download them
# on a login node). Offline mode turns a missing file into an immediate error instead of a hang.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME=${HF_HOME:-${SCRATCH:-$HOME/scratch}/hf-cache}
export PYTHONUNBUFFERED=1

echo "repo_commit=$(git -C "$repo" rev-parse HEAD 2>/dev/null || echo unknown)" \
  "dirty=$(git -C "$repo" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
echo "environment=$venv"
cat "$venv/specdec-env.json"
python "$repo/cluster/gpu_preflight.py"

cd "$repo"
echo "+ $*"
exec "$@"
