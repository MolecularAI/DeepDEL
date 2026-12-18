# Curated inputs: training data that the scripts cannot recreate

Most training inputs are processed from the raw challenge files by scripts of this repository (library and AL labels, DEL positives, DEL negatives in
`--mode rederive`, AL SMILES corrections). Some depend on hand curation, leaderboard feedback or frozen calculation results. They are shipped as data, and this folder is their
annotated record.

| File | Rows | Content |
|---|---|---|
| [`non_del_positives.csv`](non_del_positives.csv) | 74 | non-DEL positive references with `kind`, `origin`, `used_as` and an annotation: 57 literature PGK1 hinge binders (ChEMBL), 4 vendor compounds, 10 organiser structures, 3 co-crystal ligands. `sand_original` marks the 7 whose SAND embedding existed when the submitted ranking was built |
| [`confirmed_non_hits.csv`](confirmed_non_hits.csv) | 617 | confirmed non-hits (negatives) with `source`, `round`, `library` (test or validation) and an annotation: 368 validation, 50 test, 99 + 100 from the first two leaderboard rounds |
| [`MANIFEST.csv`](MANIFEST.csv) | | **every** training input, whether it can be recreated from the raw files by scripts, what can and cannot, why, who reads it and how it is verified |

The two annotated lists duplicate rows that the code reads from `data/reference/` (`training_set_*.csv`, `external_references.csv`): those files stay the inputs
of the pipeline (their SHA-256 are pinned in `configs/inputs.sha256`), and `tests/test_curated.py` fails if a list and its table ever differ.

What cannot be recreated, in short (details in `MANIFEST.csv`):

* the 74 non-DEL references and the 617 confirmed non-hits, which also form the whole NDAL table (691 rows) and 691 of the 4,639 DEL-ML rows;
* the exclusion list of the random NDAL decoy draw (the 30,000 IDs themselves are shipped);
* the [frozen challenge docking scores](../reference/README.md) used to build the shortlist
* the recorded training-row order (it affects the tree models slightly);
* external archived embeddings, optional for challenge-reference comparisons; their numerical state cannot be recovered from raw inputs alone ([Challenge reference](../../docs/REFERENCE.md)). Fresh strict runs compute new embeddings.

What can be recreated from the raw files: the DEL positives (checked on every `prepare`), the DEL negatives (`--mode rederive`: 2,568 of 2,570 identical, two ties),
the AL labels and their 10 SMILES corrections (`scripts/derive_al_corrections.py`).

When you add a training input that no script produces, add it here with an annotation and a row in `MANIFEST.csv`.
