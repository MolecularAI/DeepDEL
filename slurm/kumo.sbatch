#!/bin/bash
# Kumo Tabular in-context models (one per feature; needs the kumo environment and a GPU):  sbatch slurm/kumo.sbatch
#SBATCH --job-name=ml_kumo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kumo_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"
"$PGK2_PY_KUMO" -m pgk2delml.cli "${PGK2_CLI_OPTIONS[@]}" fit kumo
