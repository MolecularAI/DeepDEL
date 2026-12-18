# Rank a SMILES library

An inference job scores a new library using a training workspace's labels, features, and persisted fitted tree models (`<training_workspace>/models/<ensemble>/*.joblib`).
Matching trees are loaded directly. Missing trees are fitted and saved. If a saved model conflicts with the training inputs or recipe, scoring stops. For a clean retraining run, use a fresh training workspace. Kumo runs in-context inference on the GPU.

Use only trusted training workspaces. Loading a joblib model can execute code. The accompanying checksums verify consistency but cannot establish the origin of a model.
Pre-percentile raw predictions (`preds_raw/`) and Kumo per-run diagnostics (`preds_diagnostics/kumo/`) are archived alongside percentile predictions (`preds/`).

## Run

1. Complete the [training workflow](PIPELINE.md).
2. Place a CSV with `ID` and `SMILES` columns at `data/input/library.csv`, or set its path and column names in a copy of [configs/score.yaml](../configs/score.yaml).
3. Set `training_workspace` to the training run, `config` to its pipeline YAML, and `work` to an unused inference directory. The default YAML is used when `config` is null.
4. Launch from the repository root:

```bash
source env.sh
scripts/run.sh configs/score.yaml --dry-run
scripts/run.sh configs/score.yaml
```

These commands use SLURM. The default outputs are `results/scores.csv` and `results/scores_selected.csv`.
The dry run checks the configuration, input paths, training tables, feature dimensions and available provenance before submission.
Strict mode requires feature manifests. This reads the training matrices to verify their hashes, which can take a few minutes.
The fit and scoring stages validate model and prediction caches when they use them. The numerical profile and feature settings
must match the training workspace. See [Reproducibility](REPRODUCIBILITY.md#profiles).

## Without SLURM

The following sequence resolves the workspace and pipeline YAML from the same settings file used by every scoring stage.

```bash
source env.sh
export PYTHONPATH="$PWD/src"
SETTINGS=configs/score.yaml

"$PGK2_PY_CORE" -m pgk2delml.cli score check --settings "$SETTINGS"
"$PGK2_PY_CORE" -m pgk2delml.cli score library --settings "$SETTINGS"
"$PGK2_PY_CORE" -m pgk2delml.cli score features --settings "$SETTINGS"
WORK=$("$PGK2_PY_CORE" -m pgk2delml.cli score workdir --settings "$SETTINGS")
CONFIG=$("$PGK2_PY_CORE" -c 'import sys; from pgk2delml.scoring.settings import load; print(load(sys.argv[1]).config or "configs/default.yaml")' "$SETTINGS")
for model in monroe minimol sand chemeleon atomjepa; do
    interpreter="PGK2_PY_${model^^}"
    "${!interpreter}" -m pgk2delml.embeddings "$model" --work "$WORK" --config "$CONFIG"
done
"$PGK2_PY_CORE" -m pgk2delml.cli score fit delml --settings "$SETTINGS"
"$PGK2_PY_CORE" -m pgk2delml.cli score fit ndal --settings "$SETTINGS"
"$PGK2_PY_KUMO" -m pgk2delml.cli score fit kumo --settings "$SETTINGS"
"$PGK2_PY_CORE" -m pgk2delml.cli score select --settings "$SETTINGS"
```

## Settings

Paths are relative to the repository root. Unknown keys are rejected.

| Key | Default | Purpose |
|---|---|---|
| `job` | `inference` | Select the inference workflow |
| `library` | `data/input/library.csv` | Input CSV |
| `smiles_column`, `id_column` | `SMILES`, `ID` | Input columns; row numbers replace a missing ID column |
| `training_workspace` | `work` | Completed training workspace |
| `config` | `null` | Training pipeline YAML; null uses `configs/default.yaml` |
| `work` | `work_score` | Inference intermediates and caches |
| `output` | `results/scores.csv` | Whole-library output; selected rows go to `<stem>_selected.csv` |
| `n_select` | `100` | Requested selection size |
| `delml_fraction` | `0.7` | Fraction of selection slots assigned to DEL-ML; the remainder use AL similarity |
| `docking_scores` | `null` | Optional path to the library itself or a separate score CSV |
| `docking_column` | `CNN_VS` | Numeric score column, higher is better |

When reusing fitted models, point `config` to the original training YAML. Cache checks include the complete
training configuration. Changing only the inference docking settings does not change the fitted models.

## Precomputed docking scores

By default, NDAL, reference similarity and AL similarity form the shortlist. To add scores from an external
docking run, set the two paths to the same CSV when it already contains the score column.

```yaml
library: data/input/library.csv
docking_scores: data/input/library.csv
docking_column: CNN_VS
```

For a separate CSV, change `docking_scores` to its path. DeepDEL joins on the configured ID column,
falling back to `ID` or `CatalogID` in the score file. Use unique, nonempty IDs in both files.
Identifiers are text, so `0007` and `7` are distinct. For a library without IDs, use the same CSV
and keep the original SMILES row order. DeepDEL checks the inline rows against the prepared library.

- Higher scores rank first. For energies where lower is better, supply a column of negated energies.
- Use one value per ID. A blank, `NA`, `NaN` or an absent score leaves the compound eligible through the
  other rankers only. Duplicate structures share the score from the first valid occurrence.
- Scores become percentiles among scored unique compounds. Ties share their mean rank.
  The docking pool uses the training configuration's `stage1.docking_top` scaled to library size
  (default 1,000 per 184,632, minimum 100), capped by the number of scored, unlabelled compounds.
- Docking contributes only to the shortlist. DEL-ML ranking, clustering and similarity selection
  use the same rules. Save the input CSV and settings with the run. Selection logs the score file's SHA-256.

Set `docking_scores: null` to ignore score columns. Only challenge ranking automatically uses the frozen table.

## Output

| Column | Meaning |
|---|---|
| `ID`, `SMILES`, `status` | Original input and `ok`, `duplicate` or `invalid_smiles` status |
| `AL_label` | Known active-learning label, when present |
| `DEL_ML`, `DEL_ML_classical`, `DEL_ML_kumo` | Combined DEL-ML score and its two ensemble components |
| `NDAL` | Ensemble trained without DEL structures |
| `reference_similarity`, `AL_similarity` | Similarity scores used alongside NDAL for the shortlist |
| `docking_CNN_VS` | Docking percentile, empty when disabled or missing |
| `in_shortlist`, `Score` | Shortlist membership and final tiered ranking |
| `Selected`, `Selection_rank`, `Selection_slot` | Selection flag, order and DEL-ML/similarity slot |

Scores are rank percentiles within the library being scored, so changing its composition changes the scores.
Known AL compounds retain their labels as `Score` and are excluded from selection. Duplicate structures share scores, but only the first occurrence can be selected.
Invalid SMILES have no scores. Shortlist and clustering pools scale with library size; lower `n_select` if the library cannot fill the requested diverse slots.

## Numerical scope

Use a fixed strict profile, environment, hardware, batch sizes and input order for exact rerun checks.
The [reproducibility guide](REPRODUCIBILITY.md) documents subset validation and remaining full-catalogue and cross-runtime limits.
The models do not provide an applicability-domain estimate; inspect unusual structures before acting on their ranks.
