# DeepDEL

DEL-informed ensemble ranking and diversity-aware compound selection for **PGK2**, developed for the
[DREAM × CACHE Target 2035 DEL-ML challenge](https://www.synapse.org/Synapse:syn75349604/wiki/).

The workflow combines DEL selection data, non-DEL reference compounds and active-learning labels. It prepares features, fits DEL-ML and
non-DEL ensembles, and ranks either the 184,632-compound challenge library or a user-supplied SMILES library. The submitted challenge
ranking produced 15 hits in 14 clusters, with ROC-AUC 0.937 and PR-AUC 0.195 in the blind active-learning phase.
See the [method](docs/METHOD.md) for the training and selection recipe.

## 1. Set up

Run from the repository root on Linux x86_64 with `git`, `curl`, [uv](https://docs.astral.sh/uv/getting-started/installation/) and access to a CUDA
GPU for the GPU stages. Setup needs internet access to download dependencies, external model code and weights.

```bash
bash scripts/setup_envs.sh
source env.sh
```

Setup creates the core and six model environments from their lockfiles, fetches pinned external code/checkpoints, and writes the
interpreter and model locations to `env.sh`. For an existing installation, source its `env.sh` to use those environments.

Place the challenge files in `data/raw/` following the [raw input guide](data/raw/README.md). The
[reference input guide](data/reference/README.md) describes the curated training tables, decoys and frozen docking scores.
These inputs are also needed when fitting models to rank a new library.

The default configuration uses a strict numerical profile with a central seed plan. Repeatability is scoped to the recorded runtime;
fresh installations and hardware changes need their own validation. Strict runs establish a new baseline; historical comparisons use
an explicit legacy profile. See [reproducibility and runtime limits](docs/REPRODUCIBILITY.md).

## 2. Retrain the challenge models

The launcher below uses **SLURM**. Copy the training configuration and set `paths.work` to an unused directory, such as `work_train`:

```bash
cp configs/default.yaml configs/train.yaml
# Edit configs/train.yaml: set paths.work to work_train.
scripts/run.sh configs/train.yaml --dry-run
FRESH_WORK=1 scripts/run.sh configs/train.yaml
```

`--dry-run` checks the configuration and input hashes without submitting jobs. `FRESH_WORK=1` requires the configured workspace to be
unused; it does not choose a new directory name. The launcher submits preparation, features, embeddings, model fitting and selection
with job dependencies. Set `PGK2_PARTITION_CPU` and `PGK2_PARTITION_GPU` if your cluster requires explicit partitions.

With `paths.work: work_train`, the main outputs are:

| File | Content |
|---|---|
| `work_train/output/test_submission.csv` | Scores and selection flags for the challenge library |
| `work_train/output/selected_50.csv` | The selected compounds and their component scores |
| `work_train/output/component_scores.csv.gz` | Component scores for every challenge compound |

Keep the workspace: its prepared training tables and features are used when ranking other libraries. For execution **without SLURM**,
follow the [manual training commands](docs/PIPELINE.md), using the interpreters exported by `env.sh`.

## 3. Rank your own SMILES library

Prepare a CSV with a `SMILES` column and, optionally, an `ID` column. Copy the inference settings:

```bash
cp configs/score.yaml configs/rank.yaml
```

Edit these fields in `configs/rank.yaml` for your library and training workspace; paths are relative to the repository root:

```yaml
library: my_compounds.csv
training_workspace: work_train
config: configs/train.yaml
work: work_rank
output: results/scores.csv
n_select: 100
```

Keep `job: inference` in the copied file. `config` selects the same pipeline settings and numerical profile used for training;
`training_workspace` points to its prepared data, features and saved tree models. Inference reuses matching trees, fits missing
ones and stops on a model mismatch. Kumo uses the training examples as context. Use only trusted training workspaces.
Choose a separate, unused inference `work` directory for each independent run.

Submit on **SLURM**:

```bash
scripts/run.sh configs/rank.yaml --dry-run
scripts/run.sh configs/rank.yaml
```

`results/scores.csv` contains every input row with component rankings, `Score` and selection columns.
`results/scores_selected.csv` contains the selected compounds in rank order. Scores rank compounds within the supplied library.
The [scoring guide](docs/SCORING.md) covers all settings, invalid/duplicate SMILES, output columns and **local execution without SLURM**.

The challenge shortlist includes [frozen docking scores](data/reference/README.md). For new libraries,
DeepDEL uses NDAL and the two similarity scores. You can also [supply precomputed docking scores](docs/SCORING.md#precomputed-docking-scores)
in the library or a separate CSV. Both workflows run without docking software.

## Repository guide

- [Configuration files](configs/): training and inference settings.
- [Pipeline implementation](src/pgk2delml/): data preparation, features, fitting and selection.
- [Model environments](environments/) and [embedding notes](environments/embeddings.md): dependencies and checkpoint locations.
- [SLURM wrappers](slurm/): batch resources and stage entry points.
- [Tests](tests/): CPU unit and regression checks.
- [Data guide](docs/DATA.md) and [challenge reference](docs/REFERENCE.md): sources and curated inputs.

## License

DeepDEL's source code, scripts and configuration files are licensed under the [Apache License, Version 2.0](LICENSE).

The software license excludes datasets and model weights. See [data sources and terms](data/README.md) for the
challenge and reference tables. Third-party software and pretrained models retain their own licenses.
