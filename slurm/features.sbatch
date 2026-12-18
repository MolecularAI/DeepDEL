#!/bin/bash
#SBATCH --job-name=ml_features
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/features_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"
"$PGK2_PY_CORE" -m pgk2delml.cli "${PGK2_CLI_OPTIONS[@]}" features
