#!/bin/bash
# Evaluate one candidate of a block on one whole Trillium CPU node.
#
# Submitted as an array, one task per candidate, so a block's candidates run side by side on a
# node each and the block costs one candidate's wall time. A candidate is 72 single-threaded
# searches, which fit a 192-core node at one process per molecule; packing several candidates
# onto a node instead exhausts its memory, because every process loads the models and stock.
#
# The campaign driver runs off-cluster: compute nodes have no internet, so the proposer's model
# calls cannot happen here. Trillium schedules CPU jobs as whole nodes and ignores --mem.
#
#   sbatch --array=0-4 --time=00:30:00 run.slurm <block-dir> <assets-dir> [image]
#
#SBATCH --job-name=retro-candidate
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
# Stage once into the node's RAM disk and let every worker read from there.
staged="$SLURM_TMPDIR/assets"
mkdir -p "$staged"
cp "$assets"/* "$staged"/

case_dir=$(printf "%s/case-%03d" "$block" "${SLURM_ARRAY_TASK_ID:?submit this script as an array}")

opts=()
if [[ -n "$image" ]]; then opts+=(--image "$image"); fi

# A block from the agent harness carries its own panel and trial, so its measurements stay pinned to
# that campaign's definition rather than to whatever this checkout holds. A panel too large for one
# node's wall time is sharded instead, and then each case carries the shard it evaluates.
panel="$block/targets.csv"
if [[ -f "$case_dir/targets.csv" ]]; then panel="$case_dir/targets.csv"; fi
if [[ -f "$panel" ]]; then opts+=(--targets "$panel"); fi
if [[ -f "$block/trial.json" ]]; then opts+=(--trial "$block/trial.json"); fi

# Compute nodes here exhaust max_net_namespaces, so neither sandbox backend can unshare the
# network. They have no route off the cluster, so the candidate stays on the host network.
exec .venv/bin/python -u run_candidate.py \
    --case "$case_dir" \
    --assets "$staged" \
    --cores "${SLURM_CPUS_ON_NODE:-192}" \
    --share-net \
    "${opts[@]}"
