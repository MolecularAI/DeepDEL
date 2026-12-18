"""Model zoo: tree classifiers and the Kumo Tabular in-context classifier.

All models expose ``fit(X, y)`` and ``predict(X)`` (higher score = more likely a hit).
Hyper-parameters are the ones used for the submitted ranking.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np

from . import reproducibility as repro


class TreeModel:
    """Thin wrapper that returns the positive-class probability of a scikit-learn style classifier."""

    def __init__(self, estimator, serial_prediction: bool = False):
        self.estimator = estimator
        self.serial_prediction = serial_prediction

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TreeModel":
        self.estimator.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.serial_prediction:
            return self.estimator.predict_proba(X)[:, 1]
        # Forests accumulate trees as workers finish; serialize only prediction.
        n_jobs = self.estimator.n_jobs
        try:
            self.estimator.n_jobs = 1
            return self.estimator.predict_proba(X)[:, 1]
        finally:
            self.estimator.n_jobs = n_jobs


def make_tree(name: str, n_jobs: int = 16, seed: int = 0, *, reproducibility: dict | None = None) -> TreeModel:
    """``rf``, ``et``, ``lgbm`` or ``xgb`` with the fixed hyper-parameters of the submitted models."""
    strict = repro.strict_enabled(reproducibility)
    if reproducibility is not None:
        seed = repro.seed_plan(reproducibility)["tree"]
    if name in ("rf", "et"):
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

        cls = RandomForestClassifier if name == "rf" else ExtraTreesClassifier
        return TreeModel(cls(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                             class_weight="balanced_subsample", n_jobs=n_jobs, random_state=seed), serial_prediction=strict)
    if name == "lgbm":
        import lightgbm as lgb

        return TreeModel(lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=5,
                                            subsample=0.8, subsample_freq=1, colsample_bytree=0.3, reg_lambda=5.0,
                                            scale_pos_weight=13.0, n_jobs=n_jobs, random_state=seed, verbose=-1,
                                            **({"deterministic": True, "force_col_wise": True} if strict else {})))
    if name == "xgb":
        import xgboost as xgb

        return TreeModel(xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                                           colsample_bytree=0.3, min_child_weight=1, reg_lambda=5.0,
                                           scale_pos_weight=13.0, n_jobs=n_jobs, random_state=seed,
                                           tree_method="hist", verbosity=0))
    raise ValueError(f"unknown model {name!r}")


def fit_tree(name: str, X: np.ndarray, y: np.ndarray, n_jobs: int = 16, seed: int = 0, *, reproducibility: dict | None = None) -> TreeModel:
    """Fit a tree model, dropping training rows with a missing feature (e.g. a failed embedding)."""
    ok = ~np.isnan(X).any(1)
    return make_tree(name, n_jobs, seed, reproducibility=reproducibility).fit(X[ok], y[ok])


def kumo_query_chunk(cfg: dict | None = None, chunk: int | None = None) -> int:
    """Effective query batch size: strict 512, historical API/profile 20,000.

    An explicit constructor value wins over the nullable YAML option.
    """
    value = chunk if chunk is not None else (cfg or {}).get("delml", {}).get("kumo_query_chunk")
    if value is None:
        return 512 if repro.strict_enabled(cfg) else 20000
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("delml.kumo_query_chunk / KumoTabular.chunk must be a positive integer or null")
    return int(value)


class KumoTabular:
    """NVIDIA Kumo Tabular in-context classifier (no gradient training; needs a GPU and the ``sdm`` package).

    The labelled rows are the *context*. Features are reduced to the ``max_features`` best by ANOVA F-score.
    The model is run ``n_runs`` times with different seeds. The class orientation of each run is checked
    on a balanced sample of the context (AUC < 0.5 -> flip the scores), and the runs are averaged as ranks.
    Query chunks default to 512 rows in the strict profile and 20,000 in the legacy profile.
    Chunking bounds prediction memory; fitting the context still requires its full memory footprint.
    """

    def __init__(self, n_estimators: int = 8, n_runs: int = 2, max_features: int = 2000, chunk: int | None = None, *, reproducibility: dict | None = None, diagnostics=None):
        self.n_estimators, self.n_runs, self.max_features = n_estimators, n_runs, max_features
        self.chunk = kumo_query_chunk(reproducibility, chunk)
        self.reproducibility = reproducibility
        self.diagnostics = diagnostics

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KumoTabular":
        from sklearn.feature_selection import f_classif

        if X.shape[1] > self.max_features:
            f = np.nan_to_num(f_classif(X, y)[0])
            self.cols = np.argsort(-f)[: self.max_features]
        else:
            self.cols = np.arange(X.shape[1])
        self.X, self.y = X[:, self.cols], y.astype(np.int64)
        return self

    def _table(self, X: np.ndarray, y: np.ndarray | None = None):
        import pandas as pd
        import sdm
        import torch

        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        if y is not None:
            df["target"] = y
        device = repro.device(self.reproducibility)
        overrides = {"target": "categorical"} if y is not None else None
        return sdm.TableTensor.from_pandas(df=df, stypes=sdm.infer_stypes(df, overrides=overrides), device=device)

    def predict(self, X: np.ndarray) -> np.ndarray:
        repro.torch_setup(self.reproducibility)
        strict = repro.strict_enabled(self.reproducibility)
        seeds = repro.seed_plan(self.reproducibility)
        import sdm
        import torch

        device = repro.device(self.reproducibility)
        Xq = X[:, self.cols]
        query_boundaries = np.asarray([(i, min(i + self.chunk, len(Xq)))
                                       for i in range(0, len(Xq), self.chunk)], dtype=np.int64).reshape(-1, 2)
        runs = []
        for run in range(self.n_runs):
            model = sdm.models.KumoTabular(task="classification", device=device)
            ctx = self._table(self.X, self.y)
            gen = torch.Generator(device=device).manual_seed(run + seeds["kumo_run_start"])
            # SDM's RMSNorm explicitly casts to the configured autocast dtype,
            # even when autocast is disabled. Set that dtype to fp32 as well.
            with torch.amp.autocast(device, torch.float32 if strict else torch.float16,
                                    enabled=(device == "cuda" and not strict)):
                model.fit(x=ctx.drop_columns("target"), y=ctx[:, "target"], num_estimators=self.n_estimators, generator=gen)
                rs = np.random.RandomState(seeds["kumo_orientation"])  # balanced context sample for orientation
                pos, neg = np.where(self.y == 1)[0], np.where(self.y == 0)[0]
                sel = np.concatenate([rs.choice(pos, min(200, len(pos)), replace=len(pos) < 200), rs.choice(neg, 200, replace=False)])
                p = model.predict(self._table(self.X[sel])).to_pandas().iloc[:, 1].to_numpy()
                flip = (p[self.y[sel] == 1][:, None] > p[self.y[sel] == 0][None, :]).mean() < 0.5
                out = np.concatenate([model.predict(self._table(Xq[start:stop])).to_pandas().iloc[:, 1].to_numpy()
                                      for start, stop in query_boundaries])
            runs.append(1 - out if flip else out)
            if self.diagnostics is not None:
                self.diagnostics({"run": run, "seed": run + seeds["kumo_run_start"], "columns": self.cols.copy(),
                                  "orientation_rows": sel.copy(), "orientation_probabilities": p.copy(),
                                  "flipped": bool(flip), "probabilities": out.copy(),
                                  "query_chunk": self.chunk, "query_boundaries": query_boundaries.copy()})
            model.clear()
        return np.mean([r.argsort().argsort() / (len(r) - 1.0) for r in runs], axis=0)
