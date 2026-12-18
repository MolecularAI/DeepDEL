"""Training tables for the DEL-ML and non-DEL (NDAL) models.

Two modes (``mode`` in the config):

``exact``
    Read the frozen, order-preserving tables ``data/reference/training_set_{delml,ndal}.csv``. These hold the
    exact training compounds of the submitted models. The DEL positives in them are *checked* against the
    organisers' raw hit file, so the only frozen choice is which DEL negatives and confirmed non-hits were used.

``rederive``
    Rebuild the DEL tables from the raw files with the documented rules (``rederive_delml_table``). The result
    reproduces the frozen DEL-ML negatives to within a few compounds, but compound order differs, so
    models differ at the noise level.

Table columns: ``CatalogID, SMILES, label, source``. Sources:
``curated_del_positive``, ``del_negative_pool`` (DEL), ``chembl_pgk_hingebinder``, ``medchemexpress``,
``organizer_batch2``, ``pdb_cocrystal_pgk1``, ``pdb_cocrystal_pgk2`` (non-DEL positives) and
``v1/v2/val/test_confirmed_*`` (non-hits confirmed by earlier leaderboard feedback).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import chem, compounds, io
from .config import Workspace

DEL_POSITIVE = "curated_del_positive"
DEL_NEGATIVE = "del_negative_pool"
# Rule used to build the clean DEL negative pool (see docs/DATA.md):
NEG_POOL_PGK2_COUNT = 1          # reads in the PGK2 selection
NEG_POOL_ROWS = 8050             # first rows of the selection file (file order) that satisfy it
N_DEL_NEGATIVES = 2570           # DEL negatives of the submitted DEL-ML table (about 2 per positive)


def _canonical_hit_set(ws: Workspace, al: pd.DataFrame, n_jobs: int) -> set[str]:
    """Canonical SMILES of the organisers' DEL hit candidates, after removing structures that match an AL hit."""
    hits = io.read_del_hit_candidates(ws)
    canon = pd.Series(chem.canonicalize(hits.SMILES.tolist(), n_jobs)).dropna().drop_duplicates()
    al_hits = {c for c in chem.canonicalize(al.loc[al.Label == 1, "SMILES"].tolist(), n_jobs) if c}
    return set(canon) - al_hits


def load_frozen(ws: Workspace, name: str) -> pd.DataFrame:
    return io.read_reference(ws, f"training_set_{name}")


def check_frozen_positives(ws: Workspace, table: pd.DataFrame, al: pd.DataFrame, n_jobs: int = 8) -> None:
    """The frozen table's DEL positives must equal the raw organiser hits (after canonicalisation / dedup / AL filter)."""
    expected = _canonical_hit_set(ws, al, n_jobs)
    got = set(chem.canonicalize(table.loc[table.source == DEL_POSITIVE, "SMILES"].tolist(), n_jobs))
    if got != expected:
        raise AssertionError(f"frozen DEL positives differ from the raw hit file: {len(got ^ expected)} compounds differ")


def upweight_non_del_positives(table: pd.DataFrame, factor: int) -> pd.DataFrame:
    """Repeat the non-DEL positives so each appears ``factor`` times (copies are appended after the table)."""
    non_del = np.where((table.label == 1) & (table.source != DEL_POSITIVE))[0]
    idx = np.concatenate([np.arange(len(table))] + [non_del] * (factor - 1))
    return table.iloc[idx].reset_index(drop=True)


def al_training_rows(al: pd.DataFrame, test_index: np.ndarray, pos_weight: int) -> tuple[np.ndarray, np.ndarray]:
    """Compound-table rows and labels of the AL data: all negatives once, then every positive ``pos_weight`` times."""
    y = al.Label.to_numpy().astype(int)
    order = np.concatenate([np.where(y == 0)[0]] + [np.where(y == 1)[0]] * pos_weight)
    return test_index[order], y[order]


def rederive_delml_table(ws: Workspace, cfg: dict, al: pd.DataFrame, frozen: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the DEL-ML training table from raw data (documented rule; see docs/DATA.md).

    positives   organiser-curated DEL hits (canonical, deduplicated, AL-hit matches removed)
    negatives   the first ``NEG_POOL_ROWS`` selection rows with count_PGK2 == 1, canonicalised and deduplicated, ranked by
                the maximum ECFP4 Tanimoto similarity to the Enamine test + validation libraries; the ``N_DEL_NEGATIVES`` most
                similar are kept
    others      the non-DEL positives and confirmed non-hits are curated inputs and are taken from the frozen table
    """
    import duckdb

    n_jobs = cfg["n_jobs"]
    positives = sorted(_canonical_hit_set(ws, al, n_jobs))
    path = io.require(ws.raw / io.SELECTION_FILE, "Download the PGK2 DEL selection data from AIRCHECK")
    sql = f"SELECT SMILES FROM read_parquet('{path.as_posix()}') WHERE count_PGK2 = {NEG_POOL_PGK2_COUNT} LIMIT {NEG_POOL_ROWS}"
    raw = duckdb.connect().execute(sql).df().SMILES.tolist()
    canon = pd.Series(chem.canonicalize(raw, n_jobs)).dropna().drop_duplicates()
    pool = canon[~canon.isin(set(positives))].tolist()
    sims = _max_similarity_to_libraries(ws, pool, n_jobs)
    other = frozen[~frozen.source.isin([DEL_POSITIVE, DEL_NEGATIVE])]
    negatives = [pool[i] for i in np.argsort(-sims, kind="stable")[:N_DEL_NEGATIVES]]
    out = pd.concat([
        pd.DataFrame({"CatalogID": "", "SMILES": positives, "label": 1, "source": DEL_POSITIVE}),
        pd.DataFrame({"CatalogID": "", "SMILES": negatives, "label": 0, "source": DEL_NEGATIVE}),
        other,
    ], ignore_index=True)
    return out.sample(frac=1.0, random_state=cfg["seed"]).reset_index(drop=True)


def _max_similarity_to_libraries(ws: Workspace, smiles: list[str], n_jobs: int, chunk: int = 20000) -> np.ndarray:
    """Maximum ECFP4 Tanimoto similarity of each SMILES to the union of the test and validation libraries."""
    q = chem.compute_fingerprints("ecfp4", smiles, n_jobs)
    best = np.zeros(len(smiles), dtype=np.float32)
    for scope in ("test", "validation"):
        lib = io.read_library(ws, scope).SMILES.tolist()
        for i in range(0, len(lib), chunk):
            block = chem.compute_fingerprints("ecfp4", lib[i : i + chunk], n_jobs)
            best = np.maximum(best, chem.tanimoto(q, block).max(1))
    return best


def delml_table_base(ws: Workspace, cfg: dict, al: pd.DataFrame) -> pd.DataFrame:
    """DEL-ML training table (before the non-DEL positives are repeated and before the AL rows are added)."""
    frozen = load_frozen(ws, "delml")
    check_frozen_positives(ws, frozen, al, cfg["n_jobs"])
    return frozen if cfg["mode"] == "exact" else rederive_delml_table(ws, cfg, al, frozen)


def table_rows(ws: Workspace, table: pd.DataFrame) -> np.ndarray:
    """Compound-table rows of a training table."""
    return compounds.index_of(compounds.load(ws), table.SMILES)
