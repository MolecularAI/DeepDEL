# Method

## 1. Data used for training

| Source | Rows | Role |
|---|---|---|
| Organiser-curated DEL hit candidates (CACHE #7 release; PGK2 reads ≥ 5, not enriched on PGK1) | 1,378 | DEL positives (DEL-ML only) |
| Clean DEL negatives: low-signal selection structures (PGK2 count = 1), the ones most similar to the Enamine chemical space | 2,570 (DEL-ML only) | negatives |
| Non-DEL references (ChEMBL PGK1 hinge binders, vendor compounds, organiser batch-2, co-crystal ligands) | 74 | positives, repeated 5x (DEL-ML) / used with the AL data (NDAL) |
| Confirmed non-hits from earlier leaderboard rounds | 617 | negatives |
| Active-learning labels (6,580 test compounds) | 39 positives, 6,541 negatives | positives x5 (DEL-ML) or x10 (NDAL), negatives x1 |
| Random library compounds as presumed inactives | 15,000 test + 15,000 validation | NDAL only |

The DEL labels are **proxy labels** from selection read counts; they were not confirmed off-DNA.
[Data](DATA.md) explains how they are extracted and checked. [Challenge reference](REFERENCE.md) records the ordered inputs and feature-specific compatibility choices.

## 2. The two ensembles

Scores are library **rank percentiles**; members are averaged within a group, and groups are averaged with equal weight.

| | DEL-ML | NDAL (AL-only) |
|---|---|---|
| Positives | DEL hits + non-DEL references + AL hits | non-DEL references + AL hits (**no DEL positive**) |
| Tree models | 33, in 5 groups (`v1like`, `emb`, `fp`, `emb2`, `fp2`) | 24, in 3 groups (`v1like`, `emb`, `fp`) |
| In-context models | Kumo Tabular on 8 inputs | none |
| Combination | 0.5 x classical + 0.5 x Kumo | mean of the group means |

Tree models (random forest, extra trees, LightGBM, XGBoost; fixed hyper-parameters in `models.py`) run on ECFP4, FCFP4, Avalon, MACCS,
atom-pair counts, RDKit 2D descriptors and the embeddings of Monroe, MiniMol, CheMeleon, SAND and Atom-JEPA. Kumo Tabular
classifiers use the labelled rows as in-context examples (no gradient training); the best 2,000 features by ANOVA F-score are kept
and two seeds are averaged.

## 3. Selection of the 50 compounds

1. **Shortlist** (no DEL positives) = union of the top-ranked unlabelled compounds of
   NDAL (8,200), reference similarity (1,000; mean of ECFP4 percentiles to all 74 non-DEL references and SAND percentiles to the seven marked `sand_original`), the frozen `CNN_VS` scores (1,000) and ECFP4 similarity to the 39 AL hits (1,000). The challenge reference union had 10,029 compounds; its size depends on ranker overlap.
2. **35 DEL-ML slots.** Rank the shortlist by DEL-ML, Butina-cluster the top 1,000 (ECFP4 Tanimoto ≥ 0.4), and take the best-ranked member
   of each cluster, clusters in rank order.
3. **15 similarity slots.** Walk down the unlabelled compounds by ECFP4 similarity to the AL hits and keep those with Tanimoto < 0.4
   to every compound already selected.
4. **Score file.** Tier 1 the 50 selected, tier 2 the other shortlist compounds (DEL-ML order), tier 3 all remaining compounds (NDAL order).
   The percentile of this key becomes `Score`. AL hits score 1.0 and AL non-hits 0.0; AL-labelled compounds are never selected.

The 15 non-DEL slots of the *submitted* file were curated by hand from this algorithmic list (physicochemical properties, scaffold
diversity relative to the AL hits, hinge-binding motifs, visual inspection) and one compound differs from the algorithmic output; the pipeline
reproduces the algorithmic selection only.

## 4. What the DEL-ML model contributes

These numbers come from the original analysis on the algorithmic selection:

* The DEL-ML ranking fixes the 35 DEL-ML slots: the compounds are in the top 0.06 % of the whole library by DEL-ML score.
* The top 50 of the **AL-only model** (no DEL positives) overlaps the final selection by only 10 to 16 of 50 compounds (9 to 15 of the 35
  DEL-ML slots), with or without Butina clustering.
* The top 50 by **ECFP4 similarity to the AL hits** overlaps by 14 to 22 of 50 (5 to 10 of the 35 DEL-ML slots).
* Without DEL-ML the majority of the 50 compounds would differ.

## 5. A finding that matters when reading the code

Re-running the DEL-ML slot selection with the shortlist replaced by (a) NDAL's top 8,200 only, (b) the shortlist without docking, without
reference similarity or without AL similarity, or (c) the **whole unlabelled library** gives the **same 35 compounds in the same order**.
The stage-1 shortlist therefore determines the `Score` column (tiers 2 and 3, hence ROC-AUC and PR-AUC) and enforces that the selection is
made among compounds with non-DEL support, but it does not change `Sel_50` for this recipe. `scripts/pool_sensitivity.py` repeats the
check on any run; it is stated here so that the role of docking in the selection is not overestimated.

## 6. Internal evaluation

The 6,580 released AL labels were held out in ECFP4/Butina cluster-grouped cross-validation: ROC-AUC 0.896 for the DEL-ML ensemble.
These are repeated evaluations on the same 39 positives and do not estimate performance on the final submission;
the final fit uses all AL labels. The code of these experiments is not part of this repository.
