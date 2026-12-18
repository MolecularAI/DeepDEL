"""Shortlist, final 50 and the whole-library score file.

Recipe of the submitted file:

1. Stage 1 (no DEL data). Shortlist = union of the top-N unlabelled compounds of four rankers
   (NDAL 8,200, reference similarity 1,000, docking 1,000, AL-positive similarity 1,000).
2. Stage 2 (DEL-ML). Rank the shortlist by the DEL-ML score, Butina-cluster (ECFP4, Tanimoto >= 0.4) the top 1,000 and
   take the best-ranked member of each cluster in rank order -> 35 *DEL-ML slots*.
3. 15 *similarity slots*: compounds with the highest ECFP4 similarity to the AL positives that are below
   Tanimoto 0.4 to every compound already picked.
4. Score file: selected 50 > rest of the shortlist (by DEL-ML) > everything else (by NDAL); AL-labelled compounds
   get their label (1.0 / 0.0) and are never selected.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .chem import butina_clusters, rank_percentile, tanimoto


@dataclass
class Scores:
    """Per-test-compound score vectors (rank percentiles, same order as the test library) and the AL mask."""
    delml: np.ndarray
    ndal: np.ndarray
    ext: np.ndarray
    docking: np.ndarray
    alsim: np.ndarray
    unlabelled: np.ndarray        # False for the 6,580 AL-labelled compounds


def top_unlabelled(score: np.ndarray, unlabelled: np.ndarray, n: int) -> np.ndarray:
    """Boolean mask of the ``n`` highest-scoring unlabelled compounds (stable order for ties)."""
    mask = np.zeros(len(score), dtype=bool)
    eligible = np.flatnonzero(unlabelled)
    order = eligible[np.argsort(-score[eligible], kind="stable")[:n]]
    mask[order] = True
    return mask


def build_shortlist(s: Scores, cfg: dict) -> np.ndarray:
    st = cfg["stage1"]
    return (top_unlabelled(s.ndal, s.unlabelled, st["ndal_top"]) | top_unlabelled(s.ext, s.unlabelled, st["ext_top"])
            | top_unlabelled(s.docking, s.unlabelled, st["docking_top"])
            | top_unlabelled(s.alsim, s.unlabelled, st["al_similarity_top"]))


def delml_slots(score: np.ndarray, pool: np.ndarray, ecfp4: np.ndarray, cfg: dict) -> list[int]:
    """Best member of each Butina cluster of the top-ranked shortlist compounds, clusters in rank order."""
    sel = cfg["selection"]
    eligible = np.flatnonzero(pool)
    order = eligible[np.argsort(-score[eligible], kind="stable")[: sel["delml_cluster_pool"]]]
    if not len(order) or sel["n_delml_slots"] == 0:
        return []
    clusters = butina_clusters(ecfp4[order], sel["butina_threshold"])
    reps = [int(order[members[0]]) for members in sorted(clusters.values(), key=lambda m: m[0])]
    return reps[: sel["n_delml_slots"]]


def similarity_slots(picks: list[int], alsim: np.ndarray, unlabelled: np.ndarray, ecfp4: np.ndarray, cfg: dict) -> list[int]:
    """Fill the remaining slots with the compounds most similar to the AL positives (diverse from earlier picks)."""
    sel = cfg["selection"]
    out = list(picks)
    if len(out) >= sel["n_total"]:
        return out
    eligible = np.flatnonzero(unlabelled)
    order = eligible[np.argsort(-alsim[eligible], kind="stable")[: sel["similarity_slot_candidates"]]]
    for c in order:
        c = int(c)
        if c in out:
            continue
        if (tanimoto(ecfp4[[c]], ecfp4[out]) >= sel["similarity_slot_max_tanimoto"]).any():
            continue
        out.append(c)
        if len(out) == sel["n_total"]:
            break
    return out


def select_final(s: Scores, ecfp4: np.ndarray, cfg: dict) -> tuple[list[int], np.ndarray]:
    """-> (rows of the 50 selected test compounds in selection order, shortlist mask)."""
    pool = build_shortlist(s, cfg)
    picks = delml_slots(s.delml, pool, ecfp4, cfg)
    final = similarity_slots(picks, s.alsim, s.unlabelled, ecfp4, cfg)
    if len(final) != cfg["selection"]["n_total"]:
        raise RuntimeError(f"selected {len(final)} compounds instead of {cfg['selection']['n_total']}")
    return final, pool


def score_table(s: Scores, final: list[int], pool: np.ndarray, test_ids: np.ndarray, al: pd.DataFrame) -> pd.DataFrame:
    """Whole-library ``CatalogID, Score, Sel_50`` table (tiers: selected > shortlist by DEL-ML > rest by NDAL)."""
    key = np.where(pool, 10 + s.delml, s.ndal)
    key[final] = 100 + (len(final) - np.arange(len(final)))
    score = pd.Series(1e-6 + (1 - 2e-6) * rank_percentile(key), index=test_ids)
    labelled = al.set_index("CatalogID").Label
    score.loc[labelled.index[labelled == 1]] = 1.0
    score.loc[labelled.index[labelled == 0]] = 0.0
    sel = np.zeros(len(test_ids))
    sel[final] = 1.0
    return pd.DataFrame({"CatalogID": test_ids, "Score": score.to_numpy(), "Sel_50": sel})


def provenance(s: Scores, final: list[int], pool: np.ndarray, test_ids: np.ndarray, smiles: np.ndarray, n_delml: int) -> pd.DataFrame:
    """One row per selected compound with the component scores that produced it."""
    f = np.asarray(final)
    return pd.DataFrame({
        "CatalogID": test_ids[f], "slot": ["DEL-ML"] * n_delml + ["similarity"] * (len(f) - n_delml),
        "DEL_ML": s.delml[f], "NDAL": s.ndal[f], "reference_similarity": s.ext[f], "docking_CNN_VS": s.docking[f],
        "AL_similarity": s.alsim[f], "in_shortlist": pool[f], "SMILES": smiles[f],
    })
