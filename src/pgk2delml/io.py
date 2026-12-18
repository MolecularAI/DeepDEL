"""Readers for the raw challenge files and the frozen reference tables.

Raw inputs (see ``data/raw/README.md``) are never modified. Every reader returns plain DataFrames
with documented column names.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from .config import Workspace

LIBRARY_ZIP = "Val-Test-set.zip"
LIBRARY_MEMBERS = {"test": "Val-Test-set/PGK2_Test_split.csv", "validation": "Val-Test-set/PGK2_Validation_split.csv"}
AL_FILE = "active_learning_data.csv"
DEL_HITS_FILE = "DEL_hit_candidates_1.csv"
SELECTION_FILE = "PGK2_selection.parquet"
SUBMISSION_EXAMPLE = "test_submission_example.csv"


def require(path: Path, hint: str) -> Path:
    """Fail early with a pointer to the documentation when a raw file is missing."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. {hint} (see data/raw/README.md)")
    return path


def read_library(ws: Workspace, scope: str) -> pd.DataFrame:
    """Enamine validation or test library: columns ``CatalogID, SMILES`` (duplicate IDs dropped, file order kept)."""
    zpath = require(ws.raw / LIBRARY_ZIP, "Download the validation/test library from the challenge page")
    with zipfile.ZipFile(zpath) as zf:
        df = pd.read_csv(zf.open(LIBRARY_MEMBERS[scope]), encoding="latin-1")
    return df.drop_duplicates("CatalogID")[["CatalogID", "SMILES"]].reset_index(drop=True)


def read_active_learning(ws: Workspace) -> pd.DataFrame:
    """Organiser-released labels of 6,580 test compounds: ``CatalogID, Label, SMILES``.

    The organisers corrected ten wrong SMILES (all negatives); the corrections in
    ``data/reference/al_smiles_corrections.csv`` are applied here.
    """
    df = pd.read_csv(require(ws.raw / AL_FILE, "Download the active-learning release (Synapse syn77795911)"))
    df.columns = ["CatalogID" if str(c).endswith("CatalogID") else c for c in df.columns]  # tolerate a stray header prefix
    df = df.drop_duplicates("CatalogID").rename(columns={"RDKit_SMILES": "SMILES"})[["CatalogID", "Label", "SMILES"]]
    fix = pd.read_csv(ws.reference / "al_smiles_corrections.csv").set_index("CatalogID").SMILES
    hit = df.CatalogID.isin(fix.index)
    df.loc[hit, "SMILES"] = df.loc[hit, "CatalogID"].map(fix)
    return df.reset_index(drop=True)


def read_del_hit_candidates(ws: Workspace) -> pd.DataFrame:
    """Organiser-curated DEL hit candidates (CACHE Challenge #7 auxiliary release): ``SMILES, count_PGK2``."""
    return pd.read_csv(require(ws.raw / DEL_HITS_FILE, "Download the CACHE #7 auxiliary release"))


def read_reference(ws: Workspace, name: str) -> pd.DataFrame:
    """A frozen table from ``data/reference`` (see ``data/reference/README.md``)."""
    return pd.read_csv(ws.reference / f"{name}.csv")
