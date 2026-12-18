# Data: sources, labels and how they were extracted

## Raw files

The [raw input guide](../data/raw/README.md) lists the required files and checksum verification.
The [reference](../data/reference/README.md) and [curated](../data/curated/README.md) guides identify the frozen inputs supplied with the repository. Raw files are never modified by the pipeline.

## DEL selection data

`PGK2_selection.parquet` has about 7.7 M DEL structures with read counts from the PGK2 selection (`count_PGK2`), the PGK2 selection with a competing
inhibitor (`count_PGK2_with_inhibitor`) and a no-target control (`count_NTC`), z-scores of the three, and a frequent-hitter count (`historic_hits`).
There are **no explicit labels**, and PGK1 read counts are not part of the file.

### Positives (1,378)

The organisers' curated hit candidates (`DEL_hit_candidates_1.csv`): enriched in the PGK2 selection (≥ 5 reads) and not enriched on PGK1.
The file has 1,393 rows. `trainsets._canonical_hit_set` canonicalises the SMILES (RDKit), drops duplicates (1,378 unique structures remain) and
removes any structure that matches an AL hit (none does). In `exact` mode the frozen training table is *checked* against this set and the run
stops if they differ.

For orientation: the simple label "PGK2 reads ≥ 4 and zero no-target-control reads" agrees with about 77 % of these 1,378 positives.

### Negatives

* **DEL-ML (2,570).** Pool = the first 8,050 selection rows (file order) with `count_PGK2 = 1`, canonicalised and deduplicated (7,840 structures);
  these are "seen once, never enriched". The pool is ranked by the maximum ECFP4 Tanimoto similarity to the Enamine test and validation libraries and
  the 2,570 most similar structures are kept (about two negatives per positive). The reason is that a random negative is typically far from the Enamine chemical space and tells the model little about the real decision
  boundary. The rule reproduces 2,568 of the 2,570 frozen negatives when applied to the pool with the similarities saved at the time (the two differences are ties
around similarity 0.412).
* **NDAL: none.** The NDAL model uses no DEL structure at all: its table is the 691-row non-DEL base (74 non-DEL positives and 617 confirmed
  non-hits), the AL rows and the random decoys. The base excludes DEL-derived negatives; [challenge reference](REFERENCE.md) records the compatibility choices.

These are selection-derived proxy labels, not confirmed off-DNA.

### Confirmed non-hits (617) and non-DEL references (74)

Compounds from earlier leaderboard rounds that returned zero hits (368 validation, 50 test, 99 + 100 from the first two rounds) are used as negatives;
the 74 non-DEL references are literature, vendor and structural compounds (`data/reference/external_references.csv`). They are reference labels,
not confirmed PGK2 hits. Both lists are curated inputs and stay frozen in both modes.

## Active-learning labels

6,580 test compounds were released with labels (39 hits, 6,541 non-hits). Ten SMILES in the file were wrong (all non-hits); the organisers' corrections
(`data/reference/al_smiles_corrections.csv`) are applied when the file is read. Features of AL compounds are always taken from the test library
rows, so the corrections do not change any feature.

## Rows that could not be embedded

A molecule that a pretrained model cannot embed has a `NaN` row for that feature. Tree models drop such training rows, and library compounds
of Atom-JEPA with a failed conformer get the mean vector so that every test compound is scored.
