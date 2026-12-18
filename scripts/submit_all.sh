#!/usr/bin/env bash
# Submit the whole pipeline to SLURM with job dependencies (run from the repository root, after scripts/setup_envs.sh):
#
#   scripts/submit_all.sh                          # exact mode
#   MODE=rederive scripts/submit_all.sh            # re-derive the training tables from the raw DEL data
#   REFERENCE=submitted.csv scripts/submit_all.sh  # also compare the final file with a reference
#   CONFIG=configs/custom.yaml scripts/submit_all.sh
#   FRESH_WORK=1 EXPECTED_SCORE_SHA256=<sha256> scripts/submit_all.sh
#
# Optional: PGK2_PARTITION_CPU / PGK2_PARTITION_GPU choose the partitions (the cluster default is used when unset).
# INPUT_MANIFEST overrides the expected input hashes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then
    echo "usage: scripts/submit_all.sh [--dry-run]" >&2
    exit 2
fi
SLURM_SUBMIT_DIR="$PWD" source slurm/common.sh
config="${CONFIG:-configs/default.yaml}"
job="$("$PGK2_PY_CORE" -m pgk2delml.cli --config "$config" jobtype)"
if [ "$job" != training ]; then
    echo "$config describes an $job job, not a training job: run it with scripts/run.sh $config" >&2
    exit 2
fi
fresh="${FRESH_WORK:-0}"
expected_sha256="${EXPECTED_SCORE_SHA256:-}"
if [[ "$fresh" != 0 && "$fresh" != 1 ]]; then
    echo "FRESH_WORK must be 0 or 1" >&2
    exit 2
fi
if [[ -n "$expected_sha256" && ! "$expected_sha256" =~ ^[0-9a-fA-F]{64}$ ]]; then
    echo "EXPECTED_SCORE_SHA256 must contain 64 hexadecimal digits" >&2
    exit 2
fi
preflight=()
if [ -n "${INPUT_MANIFEST:-}" ]; then
    preflight+=(--manifest "$INPUT_MANIFEST")
fi
inputs="$("$PGK2_PY_CORE" -m pgk2delml.cli "${PGK2_CLI_OPTIONS[@]}" preflight "${preflight[@]}")"
if [[ ${1:-} == --dry-run ]]; then
    echo "input checksums: ok"
    echo "would run: CONFIG=$config scripts/submit_all.sh   (prepare, features, embeddings, fits, Kumo, selection)"
    exit 0
fi
printf '%s\n' "$inputs"
work="$(pgk2_workdir)"
if [ "$fresh" = 1 ]; then
    existing="$(find "$work" -mindepth 1 -maxdepth 1 -print -quit)"
    if [ -n "$existing" ] || ! mkdir "$work/.pgk2-run"; then
        echo "FRESH_WORK=1 requires an unused paths.work directory: $work" >&2
        exit 1
    fi
    cp -- "$config" "$work/.pgk2-run/config.yaml"
    printf '%s\n' "$inputs" > "$work/.pgk2-run/inputs.json"
    export CONFIG="$work/.pgk2-run/config.yaml"
fi
mkdir -p logs
cpu=(); gpu=()
[ -z "${PGK2_PARTITION_CPU:-}" ] || cpu=(--partition="$PGK2_PARTITION_CPU")
[ -z "${PGK2_PARTITION_GPU:-}" ] || gpu=(--partition="$PGK2_PARTITION_GPU")
sub() {
    local job
    job=$(sbatch --parsable --export=ALL "$@") || return
    printf '%s\n' "${job%%;*}"
}

prep=$(sub "${cpu[@]}" slurm/prepare.sbatch)
feat=$(sub "${cpu[@]}" --dependency=afterok:"$prep" slurm/features.sbatch)
emb=$(sub "${gpu[@]}" --dependency=afterok:"$prep" slurm/embeddings.sbatch)
delml=$(ENSEMBLE=delml sub "${cpu[@]}" --dependency=afterok:"$feat":"$emb" slurm/fit.sbatch)
ndal=$(ENSEMBLE=ndal sub "${cpu[@]}" --dependency=afterok:"$feat":"$emb" slurm/fit.sbatch)
kumo=$(sub "${gpu[@]}" --dependency=afterok:"$feat":"$emb" slurm/kumo.sbatch)
sel=$(sub "${cpu[@]}" --dependency=afterok:"$delml":"$ndal":"$kumo" slurm/select.sbatch)
echo "prepare $prep | features $feat | embeddings $emb | fit delml $delml, ndal $ndal | kumo $kumo | select $sel"
echo "Output on successful completion: $work/output/test_submission.csv"
