#!/bin/bash
# Training tables and compound table:  sbatch slurm/prepare.sbatch     (set MODE=rederive to rebuild the tables from the raw DEL data)
#SBATCH --job-name=ml_prepare
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/prepare_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"
"$PGK2_PY_CORE" -m pgk2delml.cli "${PGK2_CLI_OPTIONS[@]}" prepare
