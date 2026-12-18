"""The pipeline steps, in order. Each step reads and writes files in the workspace, so steps can be rerun or resumed."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import compounds, features, fitting, io, selection, stage1, trainsets
from .chem import rank_percentile
from .config import Workspace
from .ensembles import delml_score, ndal_score

FINGERPRINTS = ["ecfp4", "fcfp4", "avalon", "maccs", "atompair", "rdkit_physchem"]
EMBEDDINGS = ["monroe", "minimol", "sand", "chemeleon", "atomjepa"]


def prepare(ws: Workspace, cfg: dict) -> None:
    """Build the training tables (frozen or re-derived) and the compound table."""
    al = io.read_active_learning(ws)
    delml = trainsets.delml_table_base(ws, cfg, al)
    ndal = trainsets.load_frozen(ws, "ndal")
    tdir = ws.sub("tables")
    delml.to_csv(tdir / "training_delml.csv", index=False)
    ndal.to_csv(tdir / "training_ndal.csv", index=False)
    comp = compounds.build(ws, cfg, [delml, ndal])
    n_pos = int(delml.label.sum())
    print(f"prepare [{cfg['mode']}]: {len(comp)} compounds | DEL-ML table {len(delml)} rows ({n_pos} positives) | NDAL table {len(ndal)} rows")


def make_features(ws: Workspace, cfg: dict) -> None:
    features.build_fingerprints(ws, FINGERPRINTS, cfg["n_jobs"])


def fit(ws: Workspace, cfg: dict, ensemble: str, job: str | None = None, index: int | None = None,
        only_available: bool = False) -> None:
    """Run one job, the job with a given index (for SLURM arrays) or all jobs of an ensemble.

    ``only_available`` skips jobs whose feature matrix does not exist yet (useful while embeddings are still running).
    """
    ctx = fitting.Context(ws, cfg)
    jobs = fitting.list_jobs(ensemble, cfg)
    todo = [job] if job else ([jobs[index]] if index is not None else jobs)
    for j in todo:
        feat = j if ensemble == "kumo" else j.split("__")[1]
        if only_available and not ws.features(feat).exists():
            print(f"skip {ensemble}/{j}: feature '{feat}' not available yet")
            continue
        fitting.run_job(
            ctx,
            ensemble,
            j,
            raw_out_dir=ws.sub(f"preds_raw/{ensemble}"),
            diagnostics_dir=ws.sub("preds_diagnostics/kumo") if ensemble == "kumo" else None,
        )


def build_scores(ws: Workspace, cfg: dict) -> Scores:
    ctx = fitting.Context(ws, cfg)
    cls = fitting.load_predictions(ws, "delml", cfg)
    kumo = fitting.load_predictions(ws, "kumo", cfg)
    nd = fitting.load_predictions(ws, "ndal", cfg)
    d = delml_score(cls, kumo, cfg["delml"]["classical_weight"])
    unl = np.ones(ctx.n_test, dtype=bool)
    unl[ctx.al_test_rows] = False
    return selection.Scores(
        delml=d["delml"], ndal=ndal_score(nd),
        ext=stage1.external_similarity(ws, ctx.n_test, cfg["stage1"].get("ext_sand_references", "original"), cfg=cfg),
        docking=stage1.docking_score(ws, ctx.test_ids, path=cfg["stage1"].get("docking_table")),
        alsim=stage1.al_positive_similarity(ws, ctx.al_test_rows, ctx.y_al, ctx.n_test, cfg=cfg),
        unlabelled=unl,
    )


Scores = selection.Scores


def select(ws: Workspace, cfg: dict) -> None:
    """Compute the shortlist, the 50 selected compounds and the whole-library score file."""
    ctx = fitting.Context(ws, cfg)
    s = build_scores(ws, cfg)
    ecfp4 = features.load(ws, "ecfp4", np.arange(ctx.n_test), cfg=cfg)
    final, pool = selection.select_final(s, ecfp4, cfg)
    table = selection.score_table(s, final, pool, ctx.test_ids, ctx.al)
    example = pd.read_csv(ws.raw / io.SUBMISSION_EXAMPLE, usecols=["CatalogID"])
    table = example.merge(table, on="CatalogID", how="left")            # organisers' row order
    assert table.Score.notna().all() and len(table) == ctx.n_test and int(table.Sel_50.sum()) == cfg["selection"]["n_total"]
    out = ws.sub("output")
    table.to_csv(out / "test_submission.csv", index=False)
    smiles = ctx.comp.SMILES.to_numpy()[: ctx.n_test]
    selection.provenance(s, final, pool, ctx.test_ids, smiles, cfg["selection"]["n_delml_slots"]).to_csv(out / "selected_50.csv", index=False)
    pd.DataFrame({"CatalogID": ctx.test_ids}).assign(
        DEL_ML=s.delml, NDAL=s.ndal, reference_similarity=s.ext, docking_CNN_VS=s.docking,
        AL_similarity=s.alsim, in_shortlist=pool,
    ).to_csv(out / "component_scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(f"select: shortlist {int(pool.sum())} | wrote {out / 'test_submission.csv'} and selected_50.csv")
