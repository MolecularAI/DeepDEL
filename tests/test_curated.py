"""The annotated copies in data/curated must stay identical to the tables the pipeline reads, and every input must be documented."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CUR, REF = ROOT / "data" / "curated", ROOT / "data" / "reference"


def test_non_del_positives_match_the_reference_tables():
    pos = pd.read_csv(CUR / "non_del_positives.csv")
    ref = pd.read_csv(REF / "external_references.csv")
    assert list(pos.SMILES) == list(ref.SMILES) and list(pos.name) == list(ref.name) and list(pos.source) == list(ref.source)
    assert list(pos.sand_original) == list(ref.sand_original) and pos.sand_original.sum() == 7
    ndal = pd.read_csv(REF / "training_set_ndal.csv")
    assert set(ndal.SMILES[ndal.label == 1]) == set(pos.SMILES) and len(pos) == 74
    delml = pd.read_csv(REF / "training_set_delml.csv")
    assert set(delml.SMILES[(delml.label == 1) & (delml.source != "curated_del_positive")]) == set(pos.SMILES)
    assert pos.annotation.notna().all() and pos.origin.notna().all()


def test_confirmed_non_hits_are_the_negatives_of_the_ndal_table():
    nh = pd.read_csv(CUR / "confirmed_non_hits.csv")
    ndal = pd.read_csv(REF / "training_set_ndal.csv")
    neg = ndal[ndal.label == 0].reset_index(drop=True)
    assert len(nh) == 617 and len(ndal) == 691
    assert list(nh.CatalogID) == list(neg.CatalogID) and list(nh.SMILES) == list(neg.SMILES) and list(nh.source) == list(neg.source)
    delml = pd.read_csv(REF / "training_set_delml.csv")
    assert set(nh.CatalogID) <= set(delml.CatalogID)
    assert nh.annotation.notna().all() and set(nh.library) <= {"test", "validation"}


def test_every_input_is_listed_in_the_manifest():
    manifest = pd.read_csv(CUR / "MANIFEST.csv")
    listed = {f for f in manifest.file if not f.startswith("(")}
    on_disk = {f"reference/{p.name}" for p in REF.glob("*.csv")} | {f"curated/{p.name}" for p in CUR.glob("*.csv") if p.name != "MANIFEST.csv"}
    assert on_disk == listed, (on_disk ^ listed)
    assert set(manifest.recreatable_from_raw_by_scripts) <= {"yes", "partly", "no"}
    assert manifest.what_cannot_be_recreated_and_why.notna().all()
