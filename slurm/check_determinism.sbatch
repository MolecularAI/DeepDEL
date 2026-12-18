#!/bin/bash
#SBATCH --job-name=ml_check_det
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=00:30:00
#SBATCH --output=logs/check_determinism_%j.out
# Supply site-specific account, partition and QoS options when submitting with sbatch.
set -euo pipefail
HARNESS_ROOT="${HARNESS_ROOT:-${SLURM_SUBMIT_DIR}}"
ENV_ROOT="${ENV_ROOT:-${SLURM_SUBMIT_DIR}}"
source "$ENV_ROOT/env.sh"
export PYTHONPATH="$HARNESS_ROOT/src"
cd "$HARNESS_ROOT"
model="${MODEL:-monroe}"
key="PGK2_PY_${model^^}"
python="${!key}"
: "${WORK:?set WORK to the frozen compound workspace}"
: "${OUTPUT:?set OUTPUT to a new comparison directory}"
args=(--model "$model" --work "$WORK" --output "$OUTPUT" --n "${N:-16}" --batch-size "${BATCH_SIZE:-16}")
if [ -n "${CONFIG:-}" ]; then args+=(--config "$CONFIG"); fi
if [ "${REVERSE_DIAGNOSTIC:-0}" = 1 ]; then args+=(--reverse-diagnostic); fi
"$python" scripts/check_determinism.py "${args[@]}"
