#!/bin/bash
# Scoring run, step 3: fit one tree ensemble on the training data and apply it to the library (CPU).  Variables: ENSEMBLE=delml|ndal, SETTINGS
#SBATCH --job-name=ml_score_fit
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=logs/score_fit_%x_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"
"$PGK2_PY_CORE" -m pgk2delml.cli score fit "${ENSEMBLE:?set ENSEMBLE=delml|ndal}" --settings "${SETTINGS:-configs/score.yaml}"
