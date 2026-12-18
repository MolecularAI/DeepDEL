#!/bin/bash
# Smoke test of the five embedding environments (compares 256 compounds with work/features/*.npy):  sbatch slurm/check_embeddings.sbatch
#SBATCH --job-name=ml_check_emb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/check_embeddings_%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"
MODELS=(monroe minimol sand chemeleon atomjepa)
PYS=("$PGK2_PY_MONROE" "$PGK2_PY_MINIMOL" "$PGK2_PY_SAND" "$PGK2_PY_CHEMELEON" "$PGK2_PY_ATOMJEPA")
work="$(pgk2_workdir)"
"${PYS[$SLURM_ARRAY_TASK_ID]}" scripts/check_embeddings.py "${MODELS[$SLURM_ARRAY_TASK_ID]}" --work "$work"
