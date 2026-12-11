#!/bin/bash
#SBATCH --job-name=cheapestlunch-retro
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from benchmark/retrosynthesis}"
data="${RETRO_ROOT:-../runs/retrosynthesis}"
mkdir -p "$data"
opts=()
if [[ -n "${RETRO_IMAGE:-}" ]]; then
    opts+=(--image "$RETRO_IMAGE")
fi
python_bin=.venv/bin/python
"$python_bin" prepare_assets.py "$data/assets"
if [[ "${1:-}" == "--check" ]]; then
    exec "$python_bin" preflight.py --assets "$data/assets" "${opts[@]}"
fi
"$python_bin" preflight.py "${opts[@]}"
exec "$python_bin" campaign.py --assets "$data/assets" --out "$data/opus-xhigh" \
    --workers "$SLURM_CPUS_PER_TASK" "${opts[@]}"
