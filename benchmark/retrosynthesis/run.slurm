#!/bin/bash
# Evaluate one block of candidates on a whole Trillium CPU node.
#
# The campaign driver runs off-cluster: compute nodes have no internet, so the proposer's
# model calls cannot happen here. The driver stages a block directory under $SCRATCH, submits
# this script for it, and collects the results. Trillium schedules CPU jobs as whole 192-core
# nodes and ignores --mem, so neither is requested here.
#
#   sbatch --time=00:30:00 run.slurm <block-dir> <assets-dir> [image]
#
#SBATCH --job-name=retro-block
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
set -euo pipefail

block=${1:?usage: run.slurm <block-dir> <assets-dir> [image]}
assets=${2:?usage: run.slurm <block-dir> <assets-dir> [image]}
image=${3:-}

cd "${SLURM_SUBMIT_DIR:?submit from benchmark/retrosynthesis}"

# $HOME is read-only in jobs; keep every cache on the node.
export UV_CACHE_DIR="$SLURM_TMPDIR/uv"
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache"

# 72 processes each reading 739 MB off the shared filesystem would dominate the search itself.
# Stage once into the node's RAM disk and let every case read from there.
staged="$SLURM_TMPDIR/assets"
mkdir -p "$staged"
cp "$assets"/* "$staged"/

opts=()
[[ -n "$image" ]] && opts+=(--image "$image")

# Compute nodes here exhaust max_net_namespaces, so neither sandbox backend can unshare the
# network. They have no route off the cluster, so the candidate stays on the host network.
exec .venv/bin/python -u run_block.py \
    --block "$block" \
    --assets "$staged" \
    --cores "${SLURM_CPUS_ON_NODE:-192}" \
    --share-net \
    "${opts[@]}"
