#!/bin/bash
# Selection and score file, followed by an optional reference or checksum check.
#SBATCH --job-name=ml_select
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/select_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"
"$PGK2_PY_CORE" -m pgk2delml.cli "${PGK2_CLI_OPTIONS[@]}" select
checks=()
if [ -n "${REFERENCE:-}" ]; then
    checks+=("$REFERENCE")
fi
if [ -n "${EXPECTED_SCORE_SHA256:-}" ]; then
    checks+=(--sha256 "$EXPECTED_SCORE_SHA256")
fi
if [ "${#checks[@]}" -gt 0 ]; then
    "$PGK2_PY_CORE" -m pgk2delml.cli "${PGK2_CLI_OPTIONS[@]}" verify "${checks[@]}"
fi
