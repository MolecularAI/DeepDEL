#!/bin/bash
# Scoring run, step 1: read the library and compute its fingerprints (CPU).  Variable: SETTINGS (default configs/score.yaml)
#SBATCH --job-name=ml_score_lib
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/score_library_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"
"$PGK2_PY_CORE" -m pgk2delml.cli score library --settings "${SETTINGS:-configs/score.yaml}"
"$PGK2_PY_CORE" -m pgk2delml.cli score features --settings "${SETTINGS:-configs/score.yaml}"
