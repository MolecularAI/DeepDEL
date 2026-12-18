# Frozen reference inputs

The scoring workflow uses these curated tables produced during the challenge. Preflight verifies their SHA-256 hashes
against [`configs/inputs.sha256`](../../configs/inputs.sha256). Mode `exact` uses the frozen DEL-ML training table in
its recorded row order. Mode `rederive` rebuilds the DEL-derived portion using the documented rule in
[`trainsets.py`](../../src/pgk2delml/trainsets.py).

The tables that no script can recreate from the raw files are annotated in [`../curated/`](../curated/README.md) (`MANIFEST.csv` lists every input and its status).

| File | Rows | What it is | How it was made |
|---|---|---|---|
| `training_set_delml.csv` | 4,639 | Training table of the DEL-ML models, **row order preserved** (tree models depend slightly on it). Columns `CatalogID, SMILES, label, source` | 1,378 DEL positives (organiser file, canonicalised) + 2,570 clean DEL negatives + 74 non-DEL positives + 617 confirmed non-hits |
| `training_set_ndal.csv` | 691 | Training table of the non-DEL (NDAL) models: the 74 non-DEL positives and 617 confirmed non-hits; no DEL structure | confirmed non-hits of earlier leaderboard rounds, non-DEL references |
| `external_references.csv` | 74 | The non-DEL positive references (columns `SMILES, source, name, sand_original`; `sand_original` marks the 7 whose SAND embedding existed when the submitted file was built: they define the SAND half of the reference similarity): 57 ChEMBL PGK1 hinge binders (target CHEMBL2886, assay CHEMBL3734162, document CHEMBL3727373), 4 MedChemExpress compounds, 10 organiser batch-2 structures, 3 co-crystal ligands (PGK2 cmp 21 and 47, PGK1 cmp 45) | literature, vendor and CACHE #7 structures; reference labels, **not confirmed PGK2 hits** |
| `ndal_decoys.csv` | 30,000 | 15,000 random test-library and 15,000 random validation-library `CatalogID`s used as presumed-inactive decoys by NDAL | random draw (seed 0) excluding AL compounds and compounds picked in earlier rounds |
| `docking_cnn_vs.csv` | 184,632 | Precomputed `CNN_VS` by `CatalogID` for the test library (blank where unavailable) | frozen challenge run |
| `al_smiles_corrections.csv` | 10 | Organiser correction of ten wrong SMILES in the AL file | organisers |

DeepDEL checks the frozen table against
[the input hashes](../../configs/inputs.sha256), joins by `CatalogID` and assigns missing scores
the lowest value before ranking. The top 1,000 unlabelled compounds contribute to the
[challenge shortlist](../../docs/METHOD.md). Changing that pool can change whole-library scores
even when the same 50 compounds are selected. DeepDEL reads the saved values for this step.

The 617 confirmed non-hits are compounds from earlier validation/test submissions that returned zero hits
(`v1_confirmed_negative` 99, `v2_confirmed_negative` 100, `val_confirmed_nonhit` 368, `test_confirmed_nonhit` 50).

The [Challenge reference](../../docs/REFERENCE.md) describes compatibility with archived features and the limits of historical comparisons. Archived embeddings are optional external artifacts; the shipped tables remain the inputs for fresh runs.
