#!/usr/bin/env bash
# Build one locked environment on an Alliance login node (compute nodes have no internet).
#
#   cluster/setup-env.sh specforge|sglang|torch
#
# Installs exactly cluster/requirements/<env>.txt (exported from uv.lock) into a virtualenv named
# after the hash of its requirements, so a new lock gives a new environment and an environment
# a past run used is never modified. Prints the path; jobs find it the same way (cluster/env.sh).
#
# Environment:
#   SPECDEC_VENV_ROOT   where environments live (default: $HOME/venvs). Each one is ~10-15 GB;
#                       use project space if $HOME is tight.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
env_name=${1:?usage: cluster/setup-env.sh specforge|sglang|torch}
# shellcheck source=cluster/env.sh
source "$repo/cluster/env.sh"
venv=$(specdec_venv_path "$repo" "$env_name")

if [[ -f "$venv/specdec-env.json" ]]; then
  echo "already built: $venv"
  exit 0
fi
if [[ -e "$venv" ]]; then
  echo "incomplete environment at $venv (no receipt); remove it and rerun" >&2
  exit 1
fi

specdec_load_modules
mkdir -p "$(dirname "$venv")"
virtualenv --no-download "$venv"
specdec_activate "$venv"
pip install --no-index --upgrade pip

# Bypass the Alliance wheelhouse: it serves "+computecanada" builds that satisfy `==X` but not
# the PyPI hashes uv.lock recorded. Every package comes from PyPI and is hash-checked.
export PIP_CONFIG_FILE=/dev/null
pypi=(--no-cache-dir --index-url https://pypi.org/simple)
pip install "${pypi[@]}" --require-hashes --no-deps -r "$repo/cluster/requirements/$env_name.txt"
if [[ -f "$repo/cluster/requirements/$env_name.vcs.txt" ]]; then
  pip install "${pypi[@]}" --no-deps -r "$repo/cluster/requirements/$env_name.vcs.txt"
fi
pip install "${pypi[@]}" --no-deps -e "$repo"
pip check
specdec_link_cuda_toolkit "$venv"

python - "$venv/specdec-env.json" "$env_name" "$repo" <<'PY'
import hashlib, json, os, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

out, env_name, repo = sys.argv[1], sys.argv[2], Path(sys.argv[3])
req = repo / "cluster" / "requirements"
def sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
receipt = {
    "env": env_name,
    "requirements_sha256": sha(req / f"{env_name}.txt"),
    "vcs_requirements_sha256": sha(req / f"{env_name}.vcs.txt"),
    "uv_lock_sha256": sha(repo / "uv.lock"),
    "repo_commit": subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                  capture_output=True, text=True).stdout.strip() or None,
    "python": platform.python_version(),
    "cluster": os.environ.get("CC_CLUSTER"),
    "host": platform.node(),
    "built_at": datetime.now(timezone.utc).isoformat(),
}
Path(out).write_text(json.dumps(receipt, indent=2) + "\n")
PY
echo "built: $venv"
