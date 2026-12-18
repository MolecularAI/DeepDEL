"""Replay the challenge-reference ranking from a saved-run archive.

    python scripts/replay_saved.py --legacy /path/to/saved-run --reference challenge_reference.csv --out work/replay/challenge_reference.csv

Combines saved predictions and features with the configured active-learning labels and submission row order. No model is fitted or
embedding computed. Writes the challenge-format scores and compares the selected compounds, score values and file hashes with a reference.

Replay reads the same frozen score table as the challenge pipeline.

Saved artifacts used (paths inside --legacy):
  runs_ext/strict/fits/v4x5_w5{,_extra,_ajepa}/f-1.npz   33 DEL-ML tree models, library percentiles, keys group|feature|algorithm
  runs_ext/del5/kumo/<feature>__f-1_test.npy              8 Kumo Tabular members
  runs_ext/xdom/nd_ALN_final_f0.npz                       24 NDAL tree models (keys ...|test)
  runs_ext/twostage/ext_sim.npz                           max similarity to the non-DEL references (ECFP4, SAND)
  features/test/ecfp4.npy, features/test_ids.csv          ECFP4 bits and the test-library order
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pgk2delml import io, selection, stage1  # noqa: E402
from pgk2delml.chem import rank_percentile as lp  # noqa: E402
from pgk2delml.config import Workspace, load_config  # noqa: E402
from pgk2delml.ensembles import delml_score, ndal_score  # noqa: E402


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy", required=True, help="saved-run archive directory")
    ap.add_argument("--reference", required=True, help="challenge-reference score CSV")
    ap.add_argument("--out", default="work/replay/challenge_reference.csv")
    ap.add_argument("--config")
    args = ap.parse_args()
    leg, R = Path(args.legacy), Path(args.legacy) / "runs_ext"
    cfg = load_config(args.config)
    ws = Workspace.from_config(cfg)

    ids = pd.read_csv(leg / "features" / "test_ids.csv").CatalogID.to_numpy()
    example = pd.read_csv(ws.raw / io.SUBMISSION_EXAMPLE, usecols=["CatalogID"])
    if len(ids) != len(example) or not pd.Index(ids).is_unique or set(ids) != set(example.CatalogID):
        raise ValueError("Saved test IDs must match the challenge submission template exactly once")
    al = io.read_active_learning(ws)
    al_rows = pd.Series(np.arange(len(ids)), index=ids).reindex(al.CatalogID).to_numpy().astype(int)
    y_al = al.Label.to_numpy().astype(int)
    unl = np.ones(len(ids), bool)
    unl[al_rows] = False

    classical = {}
    for suf in ("", "_extra", "_ajepa"):
        for k, v in np.load(R / "strict" / "fits" / f"v4x5_w5{suf}" / "f-1.npz").items():
            if k.count("|") == 2:
                classical[tuple(k.split("|"))] = v
    kumo = {f: np.load(R / "del5" / "kumo" / f"{f}__f-1_test.npy") for f in cfg["delml"]["kumo_features"]}
    ndal = {tuple(k[:-5].split("|")): v for k, v in np.load(R / "xdom" / "nd_ALN_final_f0.npz").items() if k.endswith("|test")}
    d = delml_score(classical, kumo, cfg["delml"]["classical_weight"])
    es = np.load(R / "twostage" / "ext_sim.npz")
    ext = lp((lp(es["test_ecfp4"]) + lp(es["test_sand"])) / 2)
    docking = stage1.docking_score(ws, ids, path=cfg["stage1"].get("docking_table"))
    ecfp4 = np.load(leg / "features" / "test" / "ecfp4.npy").astype(np.float32)
    alsim = lp(stage1.max_tanimoto(ecfp4, ecfp4[al_rows[y_al == 1]]))

    s = selection.Scores(delml=d["delml"], ndal=ndal_score(ndal), ext=ext, docking=docking, alsim=alsim, unlabelled=unl)
    final, pool = selection.select_final(s, ecfp4, cfg)
    table = selection.score_table(s, final, pool, ids, al)
    table = example.merge(table, on="CatalogID", how="left")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    ref = pd.read_csv(args.reference, float_precision="round_trip")
    same_sel = set(table.CatalogID[table.Sel_50 == 1]) == set(ref.CatalogID[ref.Sel_50 == 1])
    n_diff = int((table.Score.to_numpy() != ref.Score.to_numpy()).sum()) if len(ref) == len(table) and (ref.CatalogID.to_numpy() == table.CatalogID.to_numpy()).all() else -1
    print(f"shortlist {int(pool.sum())} | selected {int(table.Sel_50.sum())}")
    print(f"replay    SHA-256 {sha256(out)}")
    print(f"reference SHA-256 {sha256(args.reference)}")
    print(f"same 50 selected: {same_sel} | rows with a different Score: {n_diff} of {len(table)} | byte-identical: {sha256(out) == sha256(args.reference)}")


if __name__ == "__main__":
    main()
