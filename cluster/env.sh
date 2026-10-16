# shellcheck shell=bash
# Shared by setup-env.sh (login node) and the Slurm templates (compute node). Source, don't run.

# Modules every environment is built and run with. Check `module spider python/3.12` on a new
# cluster before its first build.
specdec_load_modules() {
  module load StdEnv/2023 python/3.12
}

# Activate an environment. The python module puts Alliance's site-packages on PYTHONPATH, and one
# of them holds a `_manylinux.py` that declares every manylinux tag incompatible. pip then skips
# the PyPI wheels uv.lock pinned (torch, nvidia-*) and builds sdists instead. The environment
# holds everything it needs, so drop PYTHONPATH once it is active.
specdec_activate() {
  # shellcheck disable=SC1091
  source "$1/bin/activate"
  unset PYTHONPATH
}

# The environment directory for <repo> <env>: named after the hash of that environment's
# requirements, so the login node and the job resolve the same path without extra state.
specdec_venv_path() {
  local repo=$1 env_name=$2 req
  req="$repo/cluster/requirements/$env_name.txt"
  if [[ ! -f "$req" ]]; then
    echo "unknown environment '$env_name' (expected one of: specforge, sglang, torch)" >&2
    return 1
  fi
  local files=("$req") digest
  [[ -f "$repo/cluster/requirements/$env_name.vcs.txt" ]] && files+=("$repo/cluster/requirements/$env_name.vcs.txt")
  digest=$(cat "${files[@]}" | sha256sum | cut -c1-12)
  echo "${SPECDEC_VENV_ROOT:-$HOME/venvs}/specdec-$env_name-$digest"
}
