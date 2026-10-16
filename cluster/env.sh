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
#
# SGLang's JIT kernels (deep_gemm, flashinfer) need CUDA_HOME. The pinned image sets it to
# /usr/local/cuda; here it points at the CUDA toolkit pip installed into the environment, which
# matches the CUDA version torch was built with. The kernels it builds need libcudart.so.13 at
# load time, so its lib directory also goes on LD_LIBRARY_PATH (the image has /usr/local/cuda/lib64
# there); torch loads the same files.
#
# flashinfer also links `-lcuda` against $CUDA_HOME/lib64/stubs, which the pip toolkit lacks. The
# driver's libcuda.so is in a directory (Alliance: /usr/lib64/nvidia) that the module linker does
# not search, so put it on LIBRARY_PATH.
#
# The module toolchain links shared objects with BIND_NOW, which makes the loader resolve every
# symbol up front. flashinfer's prefill dispatch references CTA-tile instantiations it never
# builds or calls (32 at head_dim 128), so its kernels only load with ordinary lazy binding.
specdec_activate() {
  # shellcheck disable=SC1091
  source "$1/bin/activate"
  unset PYTHONPATH
  local cu libcuda
  for cu in "$1"/lib/python3*/site-packages/nvidia/cu[0-9]*; do
    [[ -x "$cu/bin/nvcc" ]] && export CUDA_HOME=$cu
  done
  [[ -n "${CUDA_HOME:-}" ]] && export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  # awk reads to the end: exiting early can SIGPIPE ldconfig, which pipefail turns into a failure.
  libcuda=$(ldconfig -p 2>/dev/null | awk '$1 == "libcuda.so" && /x86-64/ && !n++ {print $NF}') || true
  [[ -n "$libcuda" ]] && export LIBRARY_PATH="${libcuda%/*}${LIBRARY_PATH:+:$LIBRARY_PATH}"
  export FLASHINFER_EXTRA_LDFLAGS="-Wl,-z,lazy${FLASHINFER_EXTRA_LDFLAGS:+ $FLASHINFER_EXTRA_LDFLAGS}"
  return 0
}

# Give the pip CUDA toolkit the layout JIT builds link against. The wheels ship lib/libcudart.so.13
# and no development links, while sglang's JIT kernels link with `-L$CUDA_HOME/lib64 -lcudart`.
# Adds lib64 -> lib and an unversioned link for each versioned library; safe to rerun.
specdec_link_cuda_toolkit() {
  local cu lib
  for cu in "$1"/lib/python3*/site-packages/nvidia/cu[0-9]*; do
    [[ -x "$cu/bin/nvcc" ]] || continue
    [[ -e "$cu/lib64" ]] || ln -s lib "$cu/lib64"
    for lib in "$cu"/lib/lib*.so.[0-9]*; do
      [[ -e "${lib%.so.*}.so" ]] || ln -s "$(basename "$lib")" "${lib%.so.*}.so"
    done
  done
  return 0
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
