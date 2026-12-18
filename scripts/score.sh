#!/usr/bin/env bash
# Score your own SMILES library on SLURM and select compounds (docs/SCORING.md).
#
#   scripts/score.sh                 # settings in configs/score.yaml
#   scripts/score.sh my_run.yaml     # another settings file
#
# Needs the environments (scripts/setup_envs.sh) and a finished pipeline run that provides the training data (`training_workspace` in the settings).
# Optional: PGK2_PARTITION_CPU / PGK2_PARTITION_GPU choose the partitions.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export SETTINGS="${1:-configs/score.yaml}"
[ -f "$SETTINGS" ] || { echo "settings file not found: $SETTINGS" >&2; exit 1; }
SLURM_SUBMIT_DIR="$PWD" source slurm/common.sh
# check the settings and the inputs before submitting anything (also rejects a file that is not an inference job)
job="$("$PGK2_PY_CORE" -m pgk2delml.cli --config "$SETTINGS" jobtype)"
[ "$job" = inference ] || { echo "$SETTINGS describes a $job job, not an inference job: run it with scripts/run.sh $SETTINGS" >&2; exit 2; }
"$PGK2_PY_CORE" -m pgk2delml.cli score check --settings "$SETTINGS"
mkdir -p logs
cpu=(); gpu=()
[ -z "${PGK2_PARTITION_CPU:-}" ] || cpu=(--partition="$PGK2_PARTITION_CPU")
[ -z "${PGK2_PARTITION_GPU:-}" ] || gpu=(--partition="$PGK2_PARTITION_GPU")
sub() { local job; job=$(sbatch --parsable --export=ALL "$@") || return; printf '%s\n' "${job%%;*}"; }
lib=$(sub "${cpu[@]}" slurm/score_library.sbatch)
emb=$(sub "${gpu[@]}" --dependency=afterok:"$lib" slurm/score_embeddings.sbatch)
delml=$(ENSEMBLE=delml sub "${cpu[@]}" --dependency=afterok:"$lib":"$emb" slurm/score_fit.sbatch)
ndal=$(ENSEMBLE=ndal sub "${cpu[@]}" --dependency=afterok:"$lib":"$emb" slurm/score_fit.sbatch)
kumo=$(sub "${gpu[@]}" --dependency=afterok:"$lib":"$emb" slurm/score_kumo.sbatch)
sel=$(sub "${cpu[@]}" --dependency=afterok:"$delml":"$ndal":"$kumo" slurm/score_select.sbatch)
echo "library $lib | embeddings $emb | fit delml $delml, ndal $ndal | kumo $kumo | select $sel"
"$PGK2_PY_CORE" -c "
import os
from pgk2delml.scoring import settings as S
print('Output on successful completion:', S.load(os.environ['SETTINGS']).output)"
