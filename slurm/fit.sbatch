#!/bin/bash
# Fit one ensemble (all members, resumable):  ENSEMBLE=delml sbatch slurm/fit.sbatch    (delml | ndal)
# All feature matrices for the ensemble must be available.
#SBATCH --job-name=ml_fit
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=logs/fit_%x_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"
"$PGK2_PY_CORE" -m pgk2delml.cli "${PGK2_CLI_OPTIONS[@]}" fit "${ENSEMBLE:?set ENSEMBLE=delml|ndal}"
