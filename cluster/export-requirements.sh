#!/usr/bin/env bash
# Regenerate cluster/requirements/ from uv.lock. Run on the control host after every `uv lock`.
#
#   cluster/export-requirements.sh           # rewrite the files
#   cluster/export-requirements.sh --check   # fail if they differ from uv.lock (CI's lock job)
#
# Alliance clusters install with the module/virtualenv/pip recipe, not uv, so each environment is
# exported as a hash-pinned pip requirements file. pip cannot hash-check a git requirement, so the
# SpecForge commit goes in its own <env>.vcs.txt; the commit SHA pins its content instead.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out="$repo/cluster/requirements"
check=0
[[ "${1:-}" == "--check" ]] && check=1

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# <env name> <uv export selector>
envs=(
  "specforge --extra specforge"
  "sglang --extra sglang"
  "torch --group torch"
)

cd "$repo"
for spec in "${envs[@]}"; do
  read -r name selector <<<"$spec"
  # shellcheck disable=SC2086 # selector is two words on purpose
  uv export --frozen --quiet --no-dev $selector --no-emit-project --no-header \
    --no-emit-package specforge --format requirements-txt --output-file "$tmp/$name.txt"
  # shellcheck disable=SC2086
  uv export --frozen --quiet --no-dev $selector --no-emit-project --no-header --no-hashes \
    --format requirements-txt | { grep -E '^[A-Za-z0-9._-]+ @ git\+' || true; } >"$tmp/$name.vcs.txt"
  [[ -s "$tmp/$name.vcs.txt" ]] || rm "$tmp/$name.vcs.txt"
done

if ((check)); then
  if ! diff -r "$tmp" "$out" >/dev/null 2>&1; then
    diff -r "$tmp" "$out" | head -40 >&2 || true
    echo "cluster/requirements/ is stale: run cluster/export-requirements.sh and commit the result." >&2
    exit 1
  fi
  echo "cluster/requirements/ matches uv.lock"
else
  rm -rf "$out"
  mkdir -p "$out"
  cp "$tmp"/* "$out"/
  ls -1 "$out"
fi
