"""Stage 1 of the selection: rankers that use no DEL data.

* ``ndal``     AL-only tree ensemble (see ``ensembles.ndal_score``)
* ``ext``      similarity to the 74 non-DEL reference compounds (mean of the ECFP4 and SAND percentiles)
* ``docking``  precomputed scores from the frozen CNN_VS table
* ``alsim``    ECFP4 similarity to the 39 AL positives
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import compounds, features, io
from .chem import rank_percentile, tanimoto
from .config import Workspace


def max_tanimoto(query: np.ndarray, ref: np.ndarray, chunk: int = 20000) -> np.ndarray:
    return np.concatenate([tanimoto(query[i : i + chunk], ref).max(1) for i in range(0, len(query), chunk)])


def max_cosine(query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    q = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-9)
    r = ref / (np.linalg.norm(ref, axis=1, keepdims=True) + 1e-9)
    return np.nan_to_num(q @ r.T, nan=-1.0).max(1)


def external_similarity(ws: Workspace, n_test: int, sand_references: str = "original", *, cfg: dict | None = None) -> np.ndarray:
    """Percentile of the mean of (ECFP4 max-Tanimoto, SAND max-cosine) to the non-DEL reference positives.

    ECFP4 uses all 74 references. SAND uses ``sand_references``: ``original`` = the 7 compounds (``TRAIN_*``: 3 co-crystal ligands and 4 vendor
    compounds) that had a SAND embedding when the submitted file was built, which reproduces its ranker; ``all`` = all 74.
    """
    comp = compounds.load(ws)
    refs = io.read_reference(ws, "external_references")
    ref_rows = compounds.index_of(comp, refs.SMILES)
    sand_rows = ref_rows[refs.sand_original.to_numpy()] if sand_references == "original" else ref_rows
    test = np.arange(n_test)
    ecfp = max_tanimoto(features.load(ws, "ecfp4", test, cfg=cfg), features.load(ws, "ecfp4", ref_rows, cfg=cfg))
    sand = max_cosine(features.load(ws, "sand", test, cfg=cfg), features.load(ws, "sand", sand_rows, cfg=cfg))
    return rank_percentile((rank_percentile(ecfp) + rank_percentile(sand)) / 2)


def al_positive_similarity(ws: Workspace, al_test_rows: np.ndarray, y_al: np.ndarray, n_test: int, *, cfg: dict | None = None) -> np.ndarray:
    """Percentile of the maximum ECFP4 Tanimoto similarity to the AL positives."""
    X = features.load(ws, "ecfp4", np.arange(n_test), cfg=cfg)
    return rank_percentile(max_tanimoto(X, X[al_test_rows[y_al == 1]]))


def docking_score(ws: Workspace, test_ids: np.ndarray, path=None) -> np.ndarray:
    """Percentile of CNN_VS per test compound (compounds that failed docking get the lowest value).

    ``path``: CSV with columns ``CatalogID, CNN_VS`` (one score per compound). Default: the frozen table
    ``data/reference/docking_cnn_vs.csv`` from the challenge run.
    """
    df = pd.read_csv(path) if path else io.read_reference(ws, "docking_cnn_vs")
    v = df.drop_duplicates("CatalogID").set_index("CatalogID").CNN_VS.reindex(test_ids).to_numpy(dtype=float)
    return rank_percentile(np.where(np.isnan(v), np.nanmin(v), v))
