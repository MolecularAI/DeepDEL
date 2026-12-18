# Raw inputs

Place the organisers' files here before running the scoring workflow. Keep the listed filenames. Symbolic links to local copies work too.

From the repository root, check the files against [`configs/inputs.sha256`](../../configs/inputs.sha256).
The default mode, `exact`, uses the frozen training tables and needs the four raw files listed first.

```bash
source env.sh
"$PGK2_PY_CORE" -m pgk2delml.cli preflight
```

Use `"$PGK2_PY_CORE" -m pgk2delml.cli --mode rederive preflight` to check the additional DEL selection parquet.

| File | Content | Where to get it |
|---|---|---|
| `Val-Test-set.zip` | Enamine validation (244,328) and test (184,632) libraries (`Val-Test-set/PGK2_Validation_split.csv`, `.../PGK2_Test_split.csv`) | AIRCHECK data set `Uc1csiT2szUqBJIKA8uH-V1` |
| `active_learning_data.csv` | Active-learning labels of 6,580 test compounds (39 hits, 6,541 non-hits); columns `CatalogID, Label, RDKit_SMILES` | Synapse `syn77795911` |
| `DEL_hit_candidates_1.csv` | Organiser-curated DEL hit candidates (1,393 rows, 1,378 unique structures); columns `SMILES, count_PGK2` | [CACHE Challenge #7 auxiliary release](https://cache-challenge.org/challenges/finding-selective-inhibitors-of-phosphoglycerate-kinase-2) |
| `test_submission_example.csv` | Example test submission; only its `CatalogID` column (row order of the final file) is used | Challenge page |
| `PGK2_selection.parquet` (`rederive` only) | DEL selection read counts (about 7.7 M structures; PGK2, PGK2 + inhibitor and no-target-control counts, z-scores, historic hits) | AIRCHECK data set `aLNFc0QKh6hLUXlADmM8-V1` (challenge page) |

`Frequent_hitters.csv` (CACHE #7 release) is not needed to reproduce the submitted ranking.

Expected sizes and checks are enforced in code: the test library must have 184,632 compounds and the DEL hit file must reproduce
exactly 1,378 canonical structures after removing the ones that match an AL hit.

The manifest pins the required raw and reference inputs. Obtain files from the original sources subject to their
access and redistribution terms. The DEL selection parquet is 193 MB.

For deliberately changed inputs, pass `preflight --manifest PATH` with your own SHA-256 pins for every input required by
the mode. Use the same logical `data/raw/...` and `data/reference/...` names even when the run configuration points to
different directories. Pin an alternate `stage1.docking_table` under `data/reference/docking_cnn_vs.csv` in that manifest.
