#!/bin/bash
# Scoring run, step 2: pretrained embeddings of the library, one array task per model (0=monroe 1=minimol 2=sand 3=chemeleon 4=atomjepa).
# The pipeline configuration selected by scoring settings supplies the numerical profile.
#SBATCH --job-name=ml_score_emb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/score_embed_%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"
MODELS=(monroe minimol sand chemeleon atomjepa)
PYS=("$PGK2_PY_MONROE" "$PGK2_PY_MINIMOL" "$PGK2_PY_SAND" "$PGK2_PY_CHEMELEON" "$PGK2_PY_ATOMJEPA")
work="$("$PGK2_PY_CORE" -m pgk2delml.cli score workdir --settings "${SETTINGS:-configs/score.yaml}")"
pipeline_config="$("$PGK2_PY_CORE" -c 'import sys; from pgk2delml.scoring.settings import load; print(load(sys.argv[1]).config or "configs/default.yaml")' "${SETTINGS:-configs/score.yaml}")"
"${PYS[$SLURM_ARRAY_TASK_ID]}" -m pgk2delml.embeddings "${MODELS[$SLURM_ARRAY_TASK_ID]}" --work "$work" --config "$pipeline_config"
