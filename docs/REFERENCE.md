# DeepDEL challenge reference

DeepDEL implements the algorithmic PGK2 challenge ranking described in [Method](METHOD.md).
These data and feature choices remain part of the recipe for both strict runs and comparisons with archived results.

## Data and feature choices

| Component | Recipe |
|---|---|
| DEL-ML | The 4,639-row frozen table becomes 4,935 rows after repeating the 74 non-DEL positives five times; append 6,541 AL negatives and 39 AL positives repeated five times |
| NDAL | Start with 691 non-DEL rows (74 positives, 617 non-hits); append 39 AL positives repeated ten times, 6,541 AL negatives, and 15,000 decoys from each challenge library, for 37,622 rows before feature-specific exclusions |
| Reference similarity | ECFP4 uses all 74 references; SAND uses the seven marked `sand_original` in `external_references.csv` |
| NDAL CheMeleon | `ndal.original_chemeleon_gap: true` excludes the 67 references without features in the challenge fit |
| Docking | Challenge ranking reads the frozen `data/reference/docking_cnn_vs.csv` table |

Training row order, repeated positives and feature-specific exclusions affect the fitted models.
[Reference inputs](../data/reference/README.md) lists the shipped tables; [curated inputs](../data/curated/README.md) explains their origins and derivation limits.

## Archived score file

The algorithmic reference has 184,632 rows and columns `CatalogID`, `Score` and `Sel_50`.
Its SHA-256 is `a21daabc0d524159356c74185944f25ff6542ab3117e3bf6465492bc7a3fd4b1`.
This identifies the archived challenge file, not the expected output of a new strict run. The file is not distributed with the repository.
The submitted selection included one manual replacement relative to this algorithmic reference.

## Optional archive comparison

Fresh strict retraining and library ranking do not need a saved-run archive.
The optional comparison tools accept an external archive in the layout expected by their readers; directory names and NPZ keys are preserved for compatibility.
Their `--help` text describes usage; their readers define the required archive layout. Replay also reads the active-learning labels and submission row order from the raw inputs selected by `--config`.

```bash
source env.sh
export PYTHONPATH="$PWD/src"
ARCHIVE=/path/to/saved_run
REFERENCE=/path/to/challenge_reference.csv
"$PGK2_PY_CORE" scripts/replay_saved.py --legacy "$ARCHIVE" --reference "$REFERENCE" --config configs/legacy_features.yaml --out work_legacy/replay.csv
```

To refit using archived embeddings, follow the [local training stages](PIPELINE.md#without-slurm) with `CONFIG=configs/legacy_features.yaml`.
After `prepare` and `features`, replace the encoder loop with:

```bash
"$PGK2_PY_CORE" scripts/import_legacy_features.py --legacy "$ARCHIVE" --work work_legacy
```

Continue with fitting and selection. `scripts/compare_legacy.py --legacy "$ARCHIVE" --work work_legacy --out work_legacy/comparison`
compares feature and prediction stages with the saved run.

## Scope of the comparison

Replaying the saved predictions recovers the reference selection and ordering, but not the archived CSV bytes: an unsaved final rescaling
changed the last score digits in about 65,000 rows. Refitting with archived embeddings recovered the same 50 compounds, with some ordering differences.
The challenge run used unseeded Monroe conformers, automatic reduced precision for Atom-JEPA, and Kumo contexts that were not saved;
its full execution environment was not recorded. These gaps prevent exact regeneration of that numerical state.

The strict profile establishes a separate baseline with explicit numerical controls. Its validation scope is documented in
[Reproducibility](REPRODUCIBILITY.md).
