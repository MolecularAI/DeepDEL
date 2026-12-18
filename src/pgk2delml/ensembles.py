"""The two rank-averaged ensembles: DEL-ML ("DEL5") and the non-DEL AL-only model ("NDAL").

Model grid (feature, algorithm), grouped; scores are library rank percentiles, averaged within a group
and then across groups.

DEL-ML  = 0.5 x classical + 0.5 x Kumo Tabular
  classical  33 tree models in 5 groups
  Kumo       8 in-context models, one per feature, averaged
NDAL    = the 24 base tree models in 3 groups, trained without any DEL positive
"""
from __future__ import annotations

import numpy as np

from .chem import rank_percentile

BASE_GROUPS = {
    "v1like": [("ecfp4", m) for m in ("lgbm", "et", "rf")],
    "emb": [(f, m) for f in ("monroe", "minimol", "chemeleon") for m in ("xgb", "lgbm", "rf")],
    "fp": [(f, m) for f in ("avalon", "maccs", "fcfp4", "rdkit_physchem") for m in ("lgbm", "xgb", "et")],
}
EXTRA_GROUPS = {
    "emb2": [(f, m) for f in ("sand", "atomjepa") for m in ("xgb", "lgbm", "rf")],
    "fp2": [("atompair", m) for m in ("lgbm", "xgb", "et")],
}
DELML_GROUPS = {**BASE_GROUPS, **EXTRA_GROUPS}      # 24 + 9 = 33 models
NDAL_GROUPS = BASE_GROUPS                           # 24 models


def specs(groups: dict[str, list[tuple[str, str]]]) -> list[tuple[str, str, str]]:
    """Flatten a group dictionary into ``(group, feature, algorithm)`` triples."""
    return [(g, f, m) for g, members in groups.items() for f, m in members]


def group_mean(percentiles: dict[tuple[str, str, str], np.ndarray], groups: dict) -> np.ndarray:
    """Mean over groups of the mean percentile of each group's models."""
    per_group = [np.mean([v for (g, _, _), v in percentiles.items() if g == name], axis=0)
                 for name in groups if any(g == name for g, _, _ in percentiles)]
    return np.mean(per_group, axis=0)


def delml_score(classical: dict, kumo: dict[str, np.ndarray], classical_weight: float = 0.5) -> dict[str, np.ndarray]:
    """Combine the classical ensemble and the Kumo models into the DEL-ML score (all rank percentiles).

    ``classical`` maps (group, feature, algorithm) -> test-library percentile; ``kumo`` maps feature -> raw score.
    """
    cls = rank_percentile(group_mean(classical, DELML_GROUPS))
    kum = rank_percentile(np.mean([rank_percentile(v) for v in kumo.values()], axis=0))
    return {"classical": cls, "kumo": kum, "delml": rank_percentile(classical_weight * cls + (1 - classical_weight) * kum)}


def ndal_score(percentiles: dict) -> np.ndarray:
    return rank_percentile(group_mean(percentiles, NDAL_GROUPS))
