"""The compound table: every unique SMILES that any step needs, in one fixed order.

All feature matrices in ``work/features`` are row-aligned with ``work/compounds.csv``, so a data set
(test library, training set, decoys) is just an index array into it.  The first ``n_test`` rows are
the test library, in the organisers' file order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import io
from .config import Workspace


def build(ws: Workspace, cfg: dict, tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Create ``compounds.csv`` from the test library, the NDAL decoys and the training tables."""
    test = io.read_library(ws, "test")
    if len(test) != cfg["library"]["n_test"]:
        raise ValueError(f"test library has {len(test)} compounds, expected {cfg['library']['n_test']}")
    val = io.read_library(ws, "validation")
    dec = io.read_reference(ws, "ndal_decoys")
    dv = val.set_index("CatalogID").SMILES.reindex(dec.loc[dec.library == "validation", "CatalogID"])
    if dv.isna().any():
        raise ValueError("some NDAL validation decoys are missing from the validation library")
    smiles = list(test.SMILES) + list(dv.to_numpy())
    for table in tables:
        smiles += list(table.SMILES)
    comp = pd.DataFrame({"SMILES": pd.unique(pd.Series(smiles))})
    library = set(test.SMILES) | set(dv.to_numpy())
    comp["is_library"] = comp.SMILES.isin(library)      # library compounds are scored / used as decoys; others are training-only
    comp.to_csv(ws.compounds, index=False)
    return comp


def load(ws: Workspace) -> pd.DataFrame:
    return pd.read_csv(ws.compounds)


def index_of(comp: pd.DataFrame, smiles) -> np.ndarray:
    """Row of each SMILES in the compound table (raises when one is missing)."""
    idx = pd.Series(np.arange(len(comp)), index=comp.SMILES).reindex(list(smiles))
    if idx.isna().any():
        raise KeyError(f"{int(idx.isna().sum())} SMILES are not in the compound table")
    return idx.to_numpy().astype(int)
