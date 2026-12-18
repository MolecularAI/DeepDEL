#!/bin/bash
# Scoring run, step 4: component scores, selection and the output CSV (CPU).  Variable: SETTINGS
#SBATCH --job-name=ml_score_sel
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/score_select_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"
"$PGK2_PY_CORE" -m pgk2delml.cli score select --settings "${SETTINGS:-configs/score.yaml}"
