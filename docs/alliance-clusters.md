# Running on Alliance clusters (H100 and L40S)

How to run the SpecForge -> SGLang stack ([inference.md](inference.md)) on Digital Research
Alliance of Canada clusters. The environments are the same ones `uv.lock` records; only the
installer differs.

| File | Where it runs | What it does |
| --- | --- | --- |
| `cluster/export-requirements.sh` | control host (uv) | Exports each environment in `uv.lock` to `cluster/requirements/<env>.txt`, hash-pinned. CI's `lock` job fails if they are stale. |
| `cluster/setup-env.sh <env>` | cluster login node | Builds that environment with the Alliance module/virtualenv/pip recipe and writes a receipt. |
| `cluster/slurm/h100.sbatch`, `l40s.sbatch` | `sbatch` | Request the GPUs, activate the environment, run the GPU preflight, then run your command. |
| `cluster/gpu_preflight.py` | inside each job | Fails fast if torch cannot use the GPUs, and logs driver, GPUs and compute capability. |

Environments: `specforge` (draft training; sglang 0.5.18), `sglang` (serving; sglang 0.5.21, the
version in the pinned image), `torch` (the HF model-construction stack; transformers 5.5.3).

## Where the GPUs are

Observed through AllianceOps on 2026-10-16 (node configurations, not availability or allocation):

| GPU | Cluster | GPUs per node | CPU / memory per node | Notes |
| --- | --- | --- | --- | --- |
| H100 80GB | Fir | 4 | 48 / 1125 GB | by-GPU and by-node partitions |
| H100 80GB | Nibi | 8 | 112 / 2000 GB | also an 8 h interactive partition |
| H100 80GB | Rorqual | 4 | 64 / 500 GB | |
| H100 80GB | Killarney | 8 | 48 or 96 / 2011 GB | `gpubase_h100_*` |
| H100 80GB | tamIA | 4 | 48 / 488 GB | whole nodes only: use `--gpus-per-node=h100:4` |
| L40S 48GB | Killarney | 4 | 64 / 502 GB | `gpubase_l40s_*`, by far the most nodes |
| L40S 48GB | Vulcan | 4 | 64 / 503 GB | |

Partitions are chosen by Slurm from the time limit you request: tier b1 is up to 3 h, b2 up to
12 h, b3 up to 1 day, b4 up to 3 days, b5 up to 7 days. Shorter jobs start sooner, so ask for the
smallest tier the job fits in. Do not set `--partition`.

**H100 or L40S.** H100 is the target for SpecForge training: 80 GB, and SGLang's FlashAttention-4
kernels exist for Hopper. L40S (Ada, sm89) suits serving and evaluating 8B-class targets on one
GPU (48 GB), and there are many more of them. On L40S:

- FlashAttention-4 does not run. Set `SGLangServeConfig(attention_backend=...)` (SGLang's
  `--attention-backend`), and record that backend with the run, because it is a change from the
  H100 configuration.
- There is no NVLink, so keep tensor-parallel jobs on one node and expect slower TP than H100.

## One-time setup

1. **Control host.** After any `uv lock`, regenerate and commit the requirement files:

   ```bash
   cluster/export-requirements.sh
   ```

2. **Login node** of each cluster you use (compute nodes have no internet). Clone the repository
   and build the environments you need:

   ```bash
   git clone https://github.com/ipritamdash/Safety.git && cd Safety
   export SPECDEC_VENV_ROOT=$HOME/venvs   # or project space; each environment is 10-15 GB
   cluster/setup-env.sh sglang
   cluster/setup-env.sh specforge
   ```

   Each environment is named after the hash of its requirement files. A new lock builds a new
   directory, and an environment that a recorded run used is never modified. The script installs
   from PyPI with `--require-hashes`, bypassing the Alliance wheelhouse, because its
   `+computecanada` builds satisfy `==X` pins but not the hashes `uv.lock` recorded.

   The `python` module also puts Alliance's site-packages on `PYTHONPATH`, and one of them holds a
   `_manylinux.py` that marks every manylinux wheel incompatible. With it, pip skips the PyPI
   wheels the lock pins (torch, `nvidia-*`) and builds sdists. `cluster/env.sh` therefore unsets
   `PYTHONPATH` whenever it activates an environment, both in `setup-env.sh` and in jobs. Activate
   environments with `specdec_activate`, not a bare `source .../bin/activate`.

   SGLang and flashinfer compile some kernels on first use, so `specdec_activate` also points
   `CUDA_HOME` at the CUDA toolkit pip installed (`site-packages/nvidia/cu13`). Two things keep
   that toolkit usable, both found on Killarney (2026-10-16):
   - The compiler wheels (`nvidia-cuda-nvcc`, `-crt`, `nvidia-nvvm`, `nvidia-cuda-cccl`) are
     constrained in `pyproject.toml` to the CUDA minor version torch's runtime headers use (13.0).
     Unpinned, they resolved to 13.4: CCCL then rejects the build ("CUDA compiler and CUDA toolkit
     headers are incompatible") and ptxas rejects the newer PTX ("Unsupported .version").
   - The wheels ship `lib/libcudart.so.13` only, while the JIT link step uses
     `-L$CUDA_HOME/lib64 -lcudart`. `setup-env.sh` adds `lib64 -> lib` and the unversioned links
     (`specdec_link_cuda_toolkit`).
   - flashinfer (the L40S attention backend) also links `-lcuda` from `$CUDA_HOME/lib64/stubs`,
     which the wheels lack. The driver's `libcuda.so` is in `/usr/lib64/nvidia`, outside the
     module linker's search path, so `specdec_activate` adds that directory to `LIBRARY_PATH`.
   - Those kernels then load `libcudart.so.13` from `$CUDA_HOME/lib`, which `specdec_activate`
     puts on `LD_LIBRARY_PATH` (the image has `/usr/local/cuda/lib64` there).
   - The module toolchain links with BIND_NOW, and flashinfer 0.6.18's prefill kernels reference
     CTA-tile instantiations they never build or call (tile 32 at head_dim 128). They load only
     with lazy binding, so `specdec_activate` sets `FLASHINFER_EXTRA_LDFLAGS=-Wl,-z,lazy`.
     Kernels flashinfer built before this are cached under `~/.cache/sglang/.cache/flashinfer`
     and keep BIND_NOW; delete that architecture's directory (e.g. `.../0.6.18/89`) once.

3. **Models and data**, also on the login node, into the cache the jobs read (jobs run with
   `HF_HUB_OFFLINE=1`):

   ```bash
   export HF_HOME=$SCRATCH/hf-cache
   source "$(bash -c 'source cluster/env.sh; specdec_venv_path "$PWD" sglang')/bin/activate"
   hf auth login        # once, with your own token, for gated models
   hf download <model id> --revision <commit>
   ```

## Submitting

Submit from the repository root, with your allocation in `SBATCH_ACCOUNT`:

```bash
export SBATCH_ACCOUNT=<def-... or aip-...>
sbatch cluster/slurm/h100.sbatch specforge torchrun --nproc_per_node 1 <specforge train args>
sbatch --gpus-per-node=l40s:1 --time=02:00:00 cluster/slurm/l40s.sbatch sglang python -m sglang.launch_server <args>
```

Defaults are one GPU for 3 hours. Override with `--gpus-per-node=h100:N` (up to 4, or 8 on Nibi and
Killarney) and `--time`. CPU scales per GPU. Memory is requested per job (`--mem`), so with N GPUs
also pass `--mem=<120 x N>G` (H100) or `--mem=<100 x N>G` (L40S). Both stay below every node's
per-GPU share, so the job is billed as whole GPUs only.

Killarney ignores `--mem-per-gpu` and `--mem-per-cpu`: the job is allocated 8 GB of host memory
(`ReqTRES=...,mem=8G` in `scontrol show job`) whatever they ask for, and only `--mem` takes effect
(checked with held jobs, 2026-10-16). Processes over the limit are killed by the cgroup's OOM
killer, which SGLang reports as its scheduler dying with signal 9. Check `ReqTRES` after
submitting. Logs go to `slurm-<name>-<jobid>.out`. Each log starts
with the repository commit, the environment receipt and the preflight's JSON line. Keep those
lines with the results.

Request GPUs with `--gpus-per-node`, not `--gpus`. On Killarney, `--gpus=h100:1` is rejected with
"Requested node configuration is not available" while `--gpus-per-node=h100:1` and
`--gres=gpu:h100:1` are accepted (checked with `sbatch --test-only`, 2026-10-16). The jobs run on
one node, so the two mean the same thing.

## Speculative decoding benchmark

`cluster/bench_specdec.py` serves Qwen3-8B with each method and draft in
`cluster/bench/methods.json` and measures it against plain decoding on the job's GPU;
`cluster/bench_summary.py` tabulates the records. The fastest configuration per GPU and
concurrency is in `cluster/bench/optimal.json`, which has the same format, so one preset can be
measured again with `--matrix cluster/bench/optimal.json --group <gpu>-c<n>`. Results and method
notes: [speculative decoding benchmark](reports/specdec-benchmark-2026-10-16.md).

```bash
sbatch --time=01:30:00 cluster/slurm/l40s.sbatch sglang python cluster/bench_specdec.py \
  --target <Qwen3-8B snapshot> --matrix cluster/bench/methods.json --group finalists \
  --attention-backend flashinfer --prompts <mt_bench question.jsonl> --out <record>.json
```

## Exact serving parity: the pinned image

The recorded Modal runs served from `lmsysorg/sglang@sha256:2dbe4c7f…` (the full digest is in
`scripts/modal_*.py`). The `sglang` environment matches its sglang version, but not every byte of
it. When a result must be compared one-to-one with those runs, serve from the image itself:

```bash
module load apptainer
export APPTAINER_CACHEDIR=$SCRATCH/apptainer-cache
apptainer pull $SCRATCH/sglang-0.5.21.sif docker://lmsysorg/sglang@sha256:<full digest>
# then, inside a job:
apptainer exec --nv --bind $SCRATCH $SCRATCH/sglang-0.5.21.sif python3 -m sglang.launch_server <args>
```

Killarney also runs containers through Pyxis/enroot.

## Not verified yet

These hold on paper but have not been checked on a live node:

- **NVIDIA driver.** torch 2.13.0 from PyPI uses CUDA 13 and needs driver 580 or newer. Killarney
  runs 580.178.04, and the preflight passed on its H100 and L40S nodes (2026-10-16); other clusters
  are unchecked. The first job on each cluster shows the answer: the preflight prints the driver
  and exits non-zero if torch cannot use the GPUs. When the driver is new enough but CUDA still
  fails, the node is at fault: the preflight names it, and `--exclude=<node>` avoids it.
- **`python/3.12`** under `StdEnv/2023` on Vulcan (`module spider python/3.12`). On Killarney it
  resolves to 3.12.4, and `cuda-tile` 1.6.0rc5, which has no wheel, builds from source on the
  login node (2026-10-16).
- **Apptainer** on Killarney and Vulcan, and the image's own CUDA/driver requirement.
- **AllianceOps.** Its `cluster-access` project has no target yet, so `env prepare` and
  `jobs plan/submit` cannot be used for this repository until a target (cluster, account and
  workdir) is added. Everything above works with plain `sbatch` meanwhile.
