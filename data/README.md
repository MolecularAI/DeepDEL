# Data sources and terms

DeepDEL's [Apache 2.0 license](../LICENSE) covers the software. The data files in this directory and the
raw inputs downloaded separately are subject to their respective source terms.

- **Challenge data.** The [DREAM × CACHE Target 2035 challenge](https://www.synapse.org/Synapse:syn75349604/wiki/)
  provides the PGK2 selection data, compound libraries and active-learning labels through AIRCHECK and Synapse.
  Review the [challenge rules](https://www.synapse.org/Synapse:syn75349604/wiki/641053) and
  [CACHE Terms of Participation](https://cache-challenge.org/terms-and-participation) before using or sharing
  challenge inputs or derived tables.
- **Reference compounds.** The reference and training tables include 57 structures from
  [ChEMBL assay CHEMBL3734162](https://www.ebi.ac.uk/chembl/explore/assay/CHEMBL3734162).
  [ChEMBL](https://www.ebi.ac.uk/chembl/) distributes its database under
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The
  [curated list](curated/non_del_positives.csv) identifies the literature, vendor, organiser and co-crystal sources.

See the [raw input guide](raw/README.md) for downloads, the [reference guide](reference/README.md)
for the frozen tables and the [input manifest](curated/MANIFEST.csv) for how each table was assembled.
