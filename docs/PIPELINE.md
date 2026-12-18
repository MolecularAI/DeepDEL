# Retrain and rank the challenge library

Run commands from the repository root after [setup](../README.md#1-set-up) and [input placement](../data/raw/README.md).
The training workflow fits the DEL-ML and NDAL ensembles and ranks the challenge test library.
For a different library, use [Scoring](SCORING.md).

The default data mode, `exact`, reads the frozen training tables. `mode: rederive` rebuilds the DEL-derived rows from the additional
selection parquet; curated non-DEL references, feedback labels and decoy IDs remain required in both modes. Data mode is separate from
the strict/legacy numerical profile. See [Data](DATA.md) for the derivation rules and their limits.

## SLURM

Copy [configs/default.yaml](../configs/default.yaml) for a new run and set `paths.work` to an unused directory.

```bash
source env.sh
cp configs/default.yaml configs/train.yaml
# Edit paths.work in configs/train.yaml to an unused directory.
scripts/run.sh configs/train.yaml --dry-run
FRESH_WORK=1 scripts/run.sh configs/train.yaml
```

`FRESH_WORK=1` requires the configured workspace to be unused; it does not choose a new directory.
The launcher verifies inputs and submits preparation, features, embeddings, model fits and selection with dependencies.
Set `PGK2_PARTITION_CPU` and `PGK2_PARTITION_GPU` when the cluster requires explicit partitions. Logs go to `logs/`.

## Without SLURM

The same stages can run sequentially. Keep `CONFIG` fixed for every stage, including embeddings.

```bash
source env.sh
export PYTHONPATH="$PWD/src"
CONFIG=configs/default.yaml

"$PGK2_PY_CORE" -m pgk2delml.cli --config "$CONFIG" preflight
"$PGK2_PY_CORE" -m pgk2delml.cli --config "$CONFIG" prepare
"$PGK2_PY_CORE" -m pgk2delml.cli --config "$CONFIG" features
WORK=$("$PGK2_PY_CORE" -c 'import sys; from pgk2delml.config import Workspace, load_config; print(Workspace.from_config(load_config(sys.argv[1])).work)' "$CONFIG")
for model in monroe minimol sand chemeleon atomjepa; do
    interpreter="PGK2_PY_${model^^}"
    "${!interpreter}" -m pgk2delml.embeddings "$model" --work "$WORK" --config "$CONFIG"
done
"$PGK2_PY_CORE" -m pgk2delml.cli --config "$CONFIG" fit delml
"$PGK2_PY_CORE" -m pgk2delml.cli --config "$CONFIG" fit ndal
"$PGK2_PY_KUMO" -m pgk2delml.cli --config "$CONFIG" fit kumo
"$PGK2_PY_CORE" -m pgk2delml.cli --config "$CONFIG" select
```

Embeddings and Kumo require their separate environments and supported hardware. Use a fresh workspace for an independent rerun.
Cached stages resume only when the recorded inputs and settings match; see [Reproducibility](REPRODUCIBILITY.md).

## Outputs

All paths below are relative to `paths.work`.

| Path | Contents |
|---|---|
| `tables/`, `compounds.csv` | Ordered training inputs and the shared compound ledger |
| `features/` | Fingerprints, descriptors, embeddings and cache manifests |
| `preds/{delml,ndal,kumo}/` | Member predictions and cache manifests |
| `output/test_submission.csv` | Whole-library challenge score file |
| `output/selected_50.csv` | Selected compounds |
| `output/component_scores.csv.gz` | Component scores |

To check a completed score file against a known digest:

```bash
"$PGK2_PY_CORE" -m pgk2delml.cli --config "$CONFIG" verify --sha256 "$EXPECTED_SCORE_SHA256"
```

Use `verify reference.csv` for ranking agreement. Under SLURM, `EXPECTED_SCORE_SHA256` and `REFERENCE` enable these checks in the final job.

## Code map

| Module under `src/pgk2delml/` | Responsibility |
|---|---|
| `config.py`, `io.py`, `preflight.py` | Configuration, input readers and checksum checks |
| `compounds.py`, `trainsets.py` | Compound order, labels and weighted training rows |
| `chem.py`, `features.py`, `embeddings/` | Molecular features and pretrained encoders |
| `models.py`, `ensembles.py`, `fitting.py` | Model recipes, member fits and ensemble aggregation |
| `stage1.py`, `selection.py` | Similarity, shortlist, diversity selection and scores |
| `scoring/` | Ranking a user-supplied library |
| `reproducibility.py`, `artifacts.py`, `cache.py` | Numerical settings, model pins and cache validation |
| `steps.py`, `cli.py`, `verify.py` | Stage entrypoints, command line and result verification |

Feature matrices and prediction vectors follow the compound ledger. Training row order and repeated AL positives are part of the model recipe;
[data](DATA.md) and [method](METHOD.md) describe those choices.
