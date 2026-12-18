#!/bin/bash
# Pretrained embeddings, one array task per model:  sbatch slurm/embeddings.sbatch   (0=monroe 1=minimol 2=sand 3=chemeleon 4=atomjepa)
#SBATCH --job-name=ml_embed
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/embed_%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"
MODELS=(monroe minimol sand chemeleon atomjepa)
PYS=("$PGK2_PY_MONROE" "$PGK2_PY_MINIMOL" "$PGK2_PY_SAND" "$PGK2_PY_CHEMELEON" "$PGK2_PY_ATOMJEPA")
work="$(pgk2_workdir)"
"${PYS[$SLURM_ARRAY_TASK_ID]}" -m pgk2delml.embeddings "${MODELS[$SLURM_ARRAY_TASK_ID]}" --work "$work" --config "${CONFIG:-configs/default.yaml}"
