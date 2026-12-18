#!/usr/bin/env bash
# Run the job that a YAML file describes: a TRAINING job or an INFERENCE job, chosen by the `job:` key of the file.
#
#   scripts/run.sh                          # configs/default.yaml  (job: training: fit the models, score the Enamine test library)
#   scripts/run.sh configs/score.yaml       # job: inference: score your own SMILES library (docs/SCORING.md)
#   scripts/run.sh my_run.yaml --dry-run    # check the file and the inputs, print what would run, submit nothing
#
# Extra variables of a training job (FRESH_WORK, EXPECTED_SCORE_SHA256, REFERENCE, MODE, ...) are passed on to scripts/submit_all.sh.
# Optional: PGK2_PARTITION_CPU / PGK2_PARTITION_GPU choose the SLURM partitions.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
config="configs/default.yaml"; dry=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry=1 ;;
        -h|--help) sed -n 2,10p "$0"; exit 0 ;;
        *) config="$arg" ;;
    esac
done
[ -f "$config" ] || { echo "file not found: $config" >&2; exit 1; }
SLURM_SUBMIT_DIR="$PWD" source slurm/common.sh
job="$("$PGK2_PY_CORE" -m pgk2delml.cli --config "$config" jobtype)"
echo "$config: job = $job"
case "$job" in
    training)
        export CONFIG="$config"
        if [ "$dry" = 1 ]; then exec scripts/submit_all.sh --dry-run; fi
        exec scripts/submit_all.sh ;;
    inference)
        if [ "$dry" = 1 ]; then
            "$PGK2_PY_CORE" -m pgk2delml.cli score check --settings "$config"
            echo "would run: scripts/score.sh $config   (library, embeddings, fits, Kumo, selection)"
            exit 0
        fi
        exec scripts/score.sh "$config" ;;
esac
