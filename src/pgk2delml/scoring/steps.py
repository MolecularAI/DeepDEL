"""The steps of a scoring run, in order: library, features, (embeddings), fit, select.

Fits reuse verified training models when available and apply them to the new library.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import cache, compounds, features, fitting, io, selection, stage1
from ..chem import rank_percentile
from ..config import Workspace
from ..ensembles import delml_score, ndal_score
from . import library as library_step
from .settings import Settings, check_inputs, scoring_config

FINGERPRINTS = ["ecfp4", "fcfp4", "avalon", "maccs", "atompair", "rdkit_physchem"]


def _setup(s: Settings, need_library: bool = False):
    cfg = check_inputs(s, need_library=need_library, preflight=False)
    ws = s.training(cfg)
    return cfg, ws, Workspace(ws.raw, ws.reference, s.work)


def prepare_library(s: Settings) -> None:
    cfg, ws, _ = _setup(s, need_library=True)
    library_step.prepare(s, cfg["n_jobs"], label_of=library_step.al_label_of(ws, cfg["n_jobs"]))


def make_features(s: Settings) -> None:
    cfg, _, wsl = _setup(s)
    features.build_fingerprints(wsl, FINGERPRINTS, cfg["n_jobs"])


def _query(ws: Workspace, wsl: Workspace, cfg: dict, ctx):
    means: dict[str, np.ndarray] = {}

    def query(feat: str) -> np.ndarray:
        """Library matrix; a failed embedding (NaN row) is replaced by the mean of the training compounds."""
        path = wsl.features(feat)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `pgk2delml score features` / `python -m pgk2delml.embeddings {feat} --work {wsl.work}` first")
        X = features.load(wsl, feat, cfg=cfg)
        bad = np.isnan(X).any(1)
        if bad.any():
            if feat not in means:
                means[feat] = np.nanmean(features.load(ws, feat, ctx.delml_base()[0], cfg=cfg), axis=0)
            X = np.where(np.isnan(X), means[feat][None, :], X)
        return X

    query.cache_identity = lambda feat: {"compounds": cache.file_hash(wsl.compounds),
                                        "library": cache.file_hash(wsl.work / "library.csv")}
    return query


def fit(s: Settings, ensemble: str, job: str | None = None, index: int | None = None, only_available: bool = False) -> None:
    cfg, ws, wsl = _setup(s)
    ctx = fitting.Context(ws, cfg)
    query = _query(ws, wsl, cfg, ctx)

    jobs = fitting.list_jobs(ensemble, cfg)
    todo = [job] if job else ([jobs[index]] if index is not None else jobs)
    for j in todo:
        feat = j if ensemble == "kumo" else j.split("__")[1]
        if only_available and not wsl.features(feat).exists():
            print(f"skip {ensemble}/{j}: feature '{feat}' not available yet")
            continue
        fitting.run_job(
            ctx,
            ensemble,
            j,
            query=query,
            out_dir=s.work / "preds" / ensemble,
            raw_out_dir=s.work / "preds_raw" / ensemble,
            diagnostics_dir=s.work / "preds_diagnostics" / "kumo" if ensemble == "kumo" else None,
        )


def docking_percentile(s: Settings, lib: pd.DataFrame, n_compounds: int) -> np.ndarray | None:
    """Rank measured scores per unique compound using its first valid input row."""
    if s.docking_scores is None:
        return None
    values = library_step.read_docking_scores(s, lib)
    first = lib.status.eq("ok").to_numpy()
    scores = np.full(n_compounds, np.nan)
    scores[lib.compound_row.to_numpy()[first]] = values[first]
    count = np.isfinite(scores).sum()
    if not count:
        raise SystemExit("No docking scores matched first occurrences of valid compounds")
    print(f"docking: {count}/{n_compounds} compounds, column {s.docking_column}, SHA-256 {cache.file_hash(s.docking_scores)}")
    return rank_percentile(scores)


def select(s: Settings) -> pd.DataFrame:
    cfg, ws, wsl = _setup(s)
    comp = pd.read_csv(s.work / "compounds.csv")
    lib = pd.read_csv(s.work / "library.csv", dtype={"ID": str, "SMILES": str},
                      keep_default_na=False, na_values={"AL_label": [""]})
    docking = docking_percentile(s, lib, len(comp))
    ctx = fitting.Context(ws, cfg)
    query = _query(ws, wsl, cfg, ctx)
    preds = lambda ens: fitting.load_predictions(ws, ens, cfg, directory=s.work / "preds" / ens, query=query)
    d = delml_score(preds("delml"), preds("kumo"), cfg["delml"]["classical_weight"])
    ndal = ndal_score(preds("ndal"))

    lib_x = lambda name: features.load(wsl, name, cfg=cfg)
    ecfp4 = lib_x("ecfp4")
    refs = io.read_reference(ws, "external_references")
    ref_rows = compounds.index_of(ctx.comp, refs.SMILES)
    sand_rows = ref_rows[refs.sand_original.to_numpy()] if cfg["stage1"].get("ext_sand_references", "original") == "original" else ref_rows
    ecfp = stage1.max_tanimoto(ecfp4, features.load(ws, "ecfp4", ref_rows, cfg=cfg))
    sand = stage1.max_cosine(lib_x("sand"), features.load(ws, "sand", sand_rows, cfg=cfg))
    ext = rank_percentile((rank_percentile(ecfp) + rank_percentile(sand)) / 2)
    al_pos = ctx.al_test_rows[ctx.y_al == 1]
    alsim = rank_percentile(stage1.max_tanimoto(ecfp4, features.load(ws, "ecfp4", al_pos, cfg=cfg)))
    c = scoring_config(cfg, s, len(comp))
    eligible = comp.AL_label.isna().to_numpy()
    # A sparse file must never admit unscored compounds to fill the docking quota.
    if docking is not None:
        available = np.count_nonzero(eligible & np.isfinite(docking))
        c["stage1"]["docking_top"] = min(c["stage1"]["docking_top"], available)
    sc = selection.Scores(delml=d["delml"], ndal=ndal, ext=ext, alsim=alsim, unlabelled=eligible,
                          docking=np.zeros_like(ndal) if docking is None else np.nan_to_num(docking))
    pool = selection.build_shortlist(sc, c)
    picks = selection.delml_slots(sc.delml, pool, ecfp4, c)
    final = selection.similarity_slots(picks, sc.alsim, sc.unlabelled, ecfp4, c)
    if len(final) != s.n_select:
        raise SystemExit(f"only {len(final)} of the {s.n_select} requested compounds could be selected: the library is too small or too homogeneous "
                         f"({len(comp)} unique valid compounds); lower `n_select:`")

    key = np.where(pool, 10 + sc.delml, sc.ndal)          # tiers: selected > shortlist (by DEL-ML) > rest (by NDAL)
    key[final] = 100 + (len(final) - np.arange(len(final)))
    score = 1e-6 + (1 - 2e-6) * rank_percentile(key)
    lab = comp.AL_label.to_numpy()
    score = np.where(np.isnan(lab), score, lab)            # AL-labelled compounds keep their label
    selected, rank = np.zeros(len(comp), int), np.zeros(len(comp), int)
    selected[final], rank[final] = 1, np.arange(1, len(final) + 1)
    slot = np.array([""] * len(comp), dtype=object)
    slot[final] = ["DEL-ML"] * len(picks) + ["similarity"] * (len(final) - len(picks))

    per = pd.DataFrame({
        "DEL_ML": sc.delml, "DEL_ML_classical": d["classical"], "DEL_ML_kumo": d["kumo"], "NDAL": ndal, "reference_similarity": ext, "AL_similarity": alsim,
        "docking_CNN_VS": np.nan if docking is None else docking,
        "in_shortlist": pool.astype(int), "Score": score,
        "Selected": selected, "Selection_rank": rank, "Selection_slot": slot,
    })
    ok = lib.compound_row.to_numpy() >= 0
    vals = per.reindex(lib.compound_row.clip(lower=0).to_numpy()).reset_index(drop=True)
    out = lib[["ID", "SMILES", "status", "AL_label"]].copy()
    for col in per.columns:
        out[col] = np.where(ok, vals[col], "" if col == "Selection_slot" else np.nan)
    dup = (lib.status == "duplicate").to_numpy()            # selection flags only on the first occurrence
    out.loc[dup, ["Selected", "Selection_rank"]] = 0
    out.loc[dup, "Selection_slot"] = ""
    for col in ("Selected", "Selection_rank", "in_shortlist"):
        out[col] = out[col].astype("Int64")
    s.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(s.output, index=False)
    out[out.Selected == 1].sort_values("Selection_rank").to_csv(s.selected_output, index=False)
    print(f"score: {len(comp)} compounds scored | shortlist {int(pool.sum())} | {len(final)} selected ({len(picks)} DEL-ML + {len(final) - len(picks)} similarity)")
    print(f"       all rows: {s.output} | selected: {s.selected_output}")
    return out
