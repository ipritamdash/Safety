#!/bin/bash
# H100 80GB: Fir, Nibi, Rorqual, Killarney, tamIA (Trillium also lists h100).
#
#   export SBATCH_ACCOUNT=<your allocation, e.g. def-... or aip-...>
#   sbatch [--gpus-per-node=h100:N --mem=<120*N>G] [--time=HH:MM:SS] cluster/slurm/h100.sbatch <env> <command...>
#
# Defaults request one GPU for 3 hours. CPU scales per GPU; memory is a per-job --mem because
# Killarney ignores --mem-per-gpu and --mem-per-cpu and allocates 8 GB (2026-10-16), so pass
# --mem=<120 x GPUs>G with more GPUs. Both stay under every H100 node's per-GPU share (the
# smallest is Killarney's 6 cores per GPU), so a job is billed as whole GPUs and never as extra
# CPU or memory. Nodes have 4 GPUs (8 on Nibi and Killarney); tamIA only
# takes whole nodes, so use --gpus-per-node=h100:4 there. See docs/alliance-clusters.md.
#SBATCH --job-name=specdec-h100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-gpu=6
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out

source "$SLURM_SUBMIT_DIR/cluster/slurm/job.sh" "$@"
