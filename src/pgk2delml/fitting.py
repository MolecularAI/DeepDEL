"""Fit the ensemble members and write their test-library scores.

Every ensemble member is an independent *job* (``list_jobs``) whose output is one ``.npy`` file in
``work/preds/<ensemble>/``; jobs are resumable and can run in parallel (see ``slurm/``).

Training data of one member = base table rows + AL rows (+ decoys for NDAL), always scored on the full test library:

DEL-ML   base = training_set_delml (non-DEL positives x5) ; AL negatives x1, AL positives x5
NDAL     base = training_set_ndal (no DEL positive)       ; AL positives x10, AL negatives x1,
         15,000 random test-library and 15,000 validation-library compounds as presumed-inactive decoys
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import cache, compounds, features, io, models, reproducibility, trainsets
from .chem import rank_percentile
from .config import Workspace
from .ensembles import DELML_GROUPS, NDAL_GROUPS, specs


class Context:
    """Everything the fitting jobs share: compound rows of the training sets and the AL labels."""

    def __init__(self, ws: Workspace, cfg: dict):
        self.ws, self.cfg = ws, cfg
        self.comp = compounds.load(ws)
        self.n_test = cfg["library"]["n_test"]
        test = io.read_library(ws, "test")
        self.al = io.read_active_learning(ws)
        self.input_identity = {"test_table": cache.digest(test.to_json(orient="split", index=False)),
                               "active_learning": cache.digest(self.al.to_json(orient="split", index=False))}
        self.al_test_rows = pd.Series(np.arange(self.n_test), index=test.CatalogID).reindex(self.al.CatalogID).to_numpy().astype(int)
        self.y_al = self.al.Label.to_numpy().astype(int)
        self.test_ids = test.CatalogID.to_numpy()

    # --- training row sets (compound-table rows, labels) -------------------
    def delml_base(self) -> tuple[np.ndarray, np.ndarray]:
        table = pd.read_csv(self.ws.sub("tables") / "training_delml.csv")
        table = trainsets.upweight_non_del_positives(table, self.cfg["delml"]["non_del_weight"])
        return trainsets.table_rows(self.ws, table), table.label.to_numpy().astype(int)

    def delml_rows(self) -> tuple[np.ndarray, np.ndarray]:
        r, y = self.delml_base()
        ra, ya = trainsets.al_training_rows(self.al, self.al_test_rows, self.cfg["al"]["positive_weight_delml"])
        return np.r_[r, ra], np.r_[y, ya]

    def ndal_rows(self) -> tuple[np.ndarray, np.ndarray]:
        table = pd.read_csv(self.ws.sub("tables") / "training_ndal.csv")
        rb, yb = trainsets.table_rows(self.ws, table), table.label.to_numpy().astype(int)
        w = self.cfg["al"]["positive_weight_ndal"]
        pos = np.repeat(self.al_test_rows[self.y_al == 1], w)
        neg = self.al_test_rows[self.y_al == 0]
        dec = io.read_reference(self.ws, "ndal_decoys")
        val = io.read_library(self.ws, "validation").set_index("CatalogID").SMILES
        dec_rows = np.r_[
            pd.Series(np.arange(self.n_test), index=self.test_ids).reindex(dec.loc[dec.library == "test", "CatalogID"]).to_numpy().astype(int),
            compounds.index_of(self.comp, val.reindex(dec.loc[dec.library == "validation", "CatalogID"]).to_numpy()),
        ]
        rows = np.r_[rb, pos, neg, dec_rows]
        y = np.r_[yb, np.ones(len(pos), int), np.zeros(len(neg), int), np.zeros(len(dec_rows), int)]
        return rows, y


def list_jobs(ensemble: str, cfg: dict) -> list[str]:
    """Job names of one ensemble: ``delml`` (classical), ``kumo`` or ``ndal``."""
    if ensemble == "delml":
        return [f"{g}__{f}__{m}" for g, f, m in specs(DELML_GROUPS)]
    if ensemble == "ndal":
        return [f"{g}__{f}__{m}" for g, f, m in specs(NDAL_GROUPS)]
    if ensemble == "kumo":
        return list(cfg["delml"]["kumo_features"])
    raise ValueError(ensemble)


def _out(ws: Workspace, ensemble: str, job: str):
    return ws.sub(f"preds/{ensemble}") / f"{job}.npy"


def _model_out(ws: Workspace, ensemble: str, job: str):
    return ws.sub(f"models/{ensemble}") / f"{job}.joblib"


def _prepare_job(ctx: Context, ensemble: str, job: str):
    """Build the exact ordered training context before considering cache reuse."""
    ws, cfg = ctx.ws, ctx.cfg
    feat = job if ensemble == "kumo" else job.split("__")[1]
    if ensemble == "kumo":
        rows, y = ctx.delml_base()
        X = features.load(ws, feat, rows, cfg=cfg)
        ok = ~np.isnan(X).any(1)
        X, y = X[ok], y[ok]
        cap = cfg["delml"]["kumo_max_context"]
        if len(y) > cap:
            rng = np.random.default_rng(reproducibility.seed_plan(cfg)["kumo_context"])
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            keep = np.sort(np.concatenate([pos, rng.choice(neg, max(cap - len(pos), 1), replace=False)]))
            X, y = X[keep], y[keep]
        ra, ya = trainsets.al_training_rows(ctx.al, ctx.al_test_rows, cfg["al"]["positive_weight_delml"])
        X, y = np.vstack([X, features.load(ws, feat, ra, cfg=cfg)]), np.r_[y, ya]
    else:
        rows, y = ctx.delml_rows() if ensemble == "delml" else ctx.ndal_rows()
        if ensemble == "ndal" and feat == "chemeleon" and cfg.get("ndal", {}).get("original_chemeleon_gap", True):
            refs = io.read_reference(ws, "external_references")
            gap = compounds.index_of(ctx.comp, refs.SMILES[~refs.sand_original])
            keep = ~np.isin(rows, gap)
            rows, y = rows[keep], y[keep]
        X = features.load(ws, feat, rows, cfg=cfg)
    return feat, X, y


def _model_identity(ctx: Context, ensemble: str, job: str, X, y, *, feature_signatures=None, producer=None):
    """Query-independent training identity used to persist and reuse fitted tree models."""
    feat = job if ensemble == "kumo" else job.split("__")[1]
    signatures = feature_signatures if feature_signatures is not None else {}
    for part in feat.split("+"):
        if part not in signatures:
            signatures[part] = cache.file_hash(ctx.ws.features(part))
    return {"kind": "fitted_tree_model", "ensemble": ensemble, "job": job,
            "config": {k: v for k, v in ctx.cfg.items() if k != "_path"},
            "runtime": reproducibility.resolve(ctx.cfg),
            "compounds": cache.file_hash(ctx.ws.compounds),
            "features": {p: signatures[p] for p in feat.split("+")},
            "input_tables": getattr(ctx, "input_identity", {}),
            "training": cache.array_identity(X), "labels": cache.array_identity(y),
            "recipe": cache.source_identity(__file__, models.__file__, reproducibility.__file__),
            "producer": producer or {"software": cache.software("numpy", "scikit-learn", "lightgbm", "xgboost", "torch", "sdm")}}


def _identity(ctx: Context, ensemble: str, job: str, X, y, query_identity, *, feature_signatures=None, producer=None):
    feat = job if ensemble == "kumo" else job.split("__")[1]
    signatures = feature_signatures if feature_signatures is not None else {}
    for part in feat.split("+"):
        if part not in signatures:
            signatures[part] = cache.file_hash(ctx.ws.features(part))
    return {"kind": "prediction", "ensemble": ensemble, "job": job,
            "config": {k: v for k, v in ctx.cfg.items() if k != "_path"},
            "runtime": reproducibility.resolve(ctx.cfg),
            "compounds": cache.file_hash(ctx.ws.compounds),
            "features": {p: signatures[p] for p in feat.split("+")},
            "input_tables": getattr(ctx, "input_identity", {}),
            "training": cache.array_identity(X), "labels": cache.array_identity(y),
            "query": query_identity,
            "prediction_options": {"kumo_query_chunk": models.kumo_query_chunk(ctx.cfg)} if ensemble == "kumo" else {},
            "recipe": cache.source_identity(__file__, models.__file__, reproducibility.__file__),
            "producer": producer or {"software": cache.software("numpy", "scikit-learn", "lightgbm", "xgboost", "torch", "sdm")}}


def _query_identity(query, feat, Q):
    source = getattr(query, "cache_identity", None) if query is not None else None
    return {"matrix": cache.array_identity(Q), "source": source(feat) if callable(source) else source}


@cache.read_operation
def run_job(ctx: Context, ensemble: str, job: str, force: bool = False, *, query=None, out_dir=None, raw_out_dir=None,
            model_dir=None, diagnostics_dir=None) -> None:
    """Fit or load one verified member; reuse requires matching inputs, recipe and output bytes."""
    ws, cfg = ctx.ws, ctx.cfg
    reproducibility.configure(cfg)
    out = _out(ws, ensemble, job) if out_dir is None else Path(out_dir) / f"{job}.npy"
    feat, X, y = _prepare_job(ctx, ensemble, job)
    Q = query(feat) if query is not None else features.load(ws, feat, np.arange(ctx.n_test), cfg=cfg)
    producer = {"software": cache.software("numpy", "scikit-learn", "lightgbm", "xgboost", "torch", "sdm")}
    runtime_meta = None
    if ensemble == "kumo":
        reproducibility.torch_setup(cfg)
        producer.update(runtime=cache.kumo_runtime_identity(cfg), weights=cache.kumo_artifact_identity())
    else:
        runtime_meta = {"runtime_env": cache.tree_runtime_identity(cfg)}
    identity = _identity(ctx, ensemble, job, X, y, _query_identity(query, feat, Q), producer=producer)
    if out.exists() and not force:
        cache.validate(out, identity, rows=len(Q))
        if raw_out_dir is not None:
            raw_path = Path(raw_out_dir) / f"{job}.npy"
            cache.validate(raw_path, {"kind": "raw_prediction", "prediction": identity}, rows=len(Q))
        if ensemble == "kumo" and diagnostics_dir is not None:
            diag_path = Path(diagnostics_dir) / f"{job}.npz"
            cache.validate_npz(diag_path, {"kind": "kumo_diagnostics", "prediction": identity})
        return
    if ensemble == "kumo":
        ok = ~np.isnan(X).any(1)
        diag_records: list[dict] = []
        cb = diag_records.append if diagnostics_dir is not None else None
        model = models.KumoTabular(n_runs=cfg["delml"]["kumo_n_runs"], chunk=models.kumo_query_chunk(cfg),
                                   reproducibility=cfg, diagnostics=cb).fit(X[ok], y[ok])
        raw = np.asarray(model.predict(Q), np.float32)
        score = raw
        if diagnostics_dir is not None:
            arrays, run_meta = {}, []
            for rec in diag_records:
                r = int(rec["run"])
                run_meta.append({"run": r, "seed": int(rec["seed"]), "flipped": bool(rec["flipped"]),
                                 "query_chunk": int(rec["query_chunk"])})
                for key in ("columns", "orientation_rows", "orientation_probabilities", "probabilities", "query_boundaries"):
                    arrays[f"run{r}_{key}"] = np.asarray(rec[key])
            cache.save_npz(Path(diagnostics_dir) / f"{job}.npz", arrays,
                           {"kind": "kumo_diagnostics", "prediction": identity}, metadata={"runs": run_meta})
    else:
        model_path = _model_out(ws, ensemble, job) if model_dir is None else Path(model_dir) / f"{job}.joblib"
        model_id = _model_identity(ctx, ensemble, job, X, y, producer=producer)
        if model_path.exists() and not force:
            model = cache.load_model(model_path, model_id)
            if isinstance(model, models.TreeModel):
                model.serial_prediction = reproducibility.strict_enabled(cfg)
        else:
            algo = job.split("__")[2]
            model = models.fit_tree(algo, X, y, cfg["n_jobs"], cfg["seed"], reproducibility=cfg)
            if isinstance(model, models.TreeModel):
                cache.save_model(model_path, model, model_id, metadata=runtime_meta)
        raw = np.asarray(model.predict(Q))
        score = rank_percentile(raw).astype(np.float32)
    if raw_out_dir is not None:
        cache.save(Path(raw_out_dir) / f"{job}.npy", raw,
                   {"kind": "raw_prediction", "prediction": identity}, rows=len(Q), metadata=runtime_meta)
    cache.save(out, score, identity, rows=len(Q), metadata=runtime_meta)
    print(f"{ensemble}/{job}: saved {score.shape}", flush=True)


@cache.read_operation
def load_predictions(ws: Workspace, ensemble: str, cfg: dict, directory=None, *, query=None) -> dict:
    """Read verified members for the current training and ordered query inputs.

    Alternate output directories require the query callable used during fitting.
    Digests are reused only within this operation, never across input changes.
    """
    if directory is not None and query is None:
        raise ValueError("Loading alternate-library predictions requires query= to verify ordered inputs")
    ctx = Context(ws, cfg)
    out, queries, feature_signatures = {}, {}, {}
    for job in list_jobs(ensemble, cfg):
        path = _out(ws, ensemble, job) if directory is None else Path(directory) / f"{job}.npy"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: {ensemble} job {job} has not run")
        feat, X, y = _prepare_job(ctx, ensemble, job)
        if feat not in queries:
            Q = query(feat) if query is not None else features.load(ws, feat, np.arange(ctx.n_test), cfg=cfg)
            queries[feat] = (_query_identity(query, feat, Q), len(Q))
        query_identity, n_query = queries[feat]
        identity = _identity(ctx, ensemble, job, X, y, query_identity, feature_signatures=feature_signatures)
        stored = cache.read_manifest(path)["identity"]
        # Producer packages may differ from the selection environment (notably Kumo).
        # Compare all computation inputs while retaining recorded producer provenance.
        identity["producer"] = stored.get("producer")
        cache.validate(path, identity, rows=n_query)
        out[job if ensemble == "kumo" else tuple(job.split("__"))] = np.load(path, allow_pickle=False)
    return out
