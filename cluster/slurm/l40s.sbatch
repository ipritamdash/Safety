#!/bin/bash
# L40S 48GB (Ada, sm89): Killarney and Vulcan.
#
#   export SBATCH_ACCOUNT=<your allocation, e.g. aip-...>
#   sbatch [--gpus-per-node=l40s:N --mem=<100*N>G] [--time=HH:MM:SS] cluster/slurm/l40s.sbatch <env> <command...>
#
# Defaults request one GPU for 3 hours, below a node's per-GPU share of CPU and memory (nodes have
# 4 GPUs, 64 cores and ~500 GB, so 16 cores and ~125 GB per GPU). Memory is a per-job --mem
# because Killarney ignores --mem-per-gpu and allocates 8 GB (2026-10-16): pass
# --mem=<100 x GPUs>G with more GPUs. L40S has no NVLink and no
# FlashAttention-4 kernels: pass an explicit SGLang --attention-backend and keep tensor-parallel
# jobs within one node. See docs/alliance-clusters.md.
#SBATCH --job-name=specdec-l40s
#SBATCH --nodes=1
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out

source "$SLURM_SUBMIT_DIR/cluster/slurm/job.sh" "$@"
