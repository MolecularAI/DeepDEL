#!/bin/bash
#SBATCH --job-name=ml_subset_det
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=00:30:00
#SBATCH --output=logs/subset_determinism_%j.out
set -euo pipefail
# Submit from the repository root. Read existing environments; do not recreate them.
# Supply your site's account/partition/QoS and suitable resource overrides to sbatch;
# the resource headers above are defaults, not a guarantee every context fits.
# ENV_ROOT=/path/to/original RUN_ROOT=/path/to/full_fixture STAGE=encoders MODEL=monroe RUN=A sbatch ...
HARNESS_ROOT="${HARNESS_ROOT:-${SLURM_SUBMIT_DIR}}"
ENV_ROOT="${ENV_ROOT:-${SLURM_SUBMIT_DIR}}"
source "$ENV_ROOT/env.sh"
export PYTHONPATH="$HARNESS_ROOT/src"
cd "$HARNESS_ROOT"
: "${RUN_ROOT:?set RUN_ROOT to prepared full_fixture}"
stage="${STAGE:-encoders}"
run="${RUN:-A}"
args=("$stage" --root "$RUN_ROOT" --run "$run")
if [ "$stage" = encoders ] && [ -n "${MODEL:-}" ]; then args+=(--models "$MODEL"); fi
if [ "${REUSE_ONLY:-0}" = 1 ]; then args+=(--reuse-only); fi
"$PGK2_PY_CORE" scripts/check_reproducibility.py "${args[@]}"
