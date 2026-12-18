#!/bin/bash
# Scoring run, step 3b: the 8 Kumo Tabular in-context models (GPU; about 11 minutes each for 185,000 compounds).  Variable: SETTINGS
#SBATCH --job-name=ml_score_kumo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/score_kumo_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"
"$PGK2_PY_KUMO" -m pgk2delml.cli score fit kumo --settings "${SETTINGS:-configs/score.yaml}"
