"""Compare workspace features and predictions with a saved-run archive.

    python scripts/compare_legacy.py --legacy /path/to/saved-run --work work --out work/legacy_comparison

Stages compared, in pipeline order (the first row that is not "identical" is the first divergence):
  1. library features (fingerprints and the five embeddings), all 184,632 test compounds;
  2. training-set features (the compounds of the DEL-ML and NDAL tables);
  3. predictions of the 33 DEL-ML tree models, the 24 NDAL tree models and the 8 Kumo models.
For predictions it reports Spearman correlation, maximum absolute difference and the overlap of the top 100 / 1,000 compounds.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FEATURES = ["ecfp4", "fcfp4", "avalon", "maccs", "atompair", "rdkit_physchem", "monroe", "minimol", "sand", "chemeleon", "atomjepa"]
N = 184632


def compare_matrix(new: np.ndarray, old: np.ndarray) -> dict:
    ok = ~(np.isnan(new).any(1) | np.isnan(old).any(1))
    n, o = new[ok].astype(np.float64), old[ok].astype(np.float64)
    d = np.abs(n - o).max(1)
    cos = (n * o).sum(1) / (np.linalg.norm(n, axis=1) * np.linalg.norm(o, axis=1) + 1e-12)
    return {"rows": len(new), "rows_compared": int(ok.sum()), "nan_rows_new": int(np.isnan(new).any(1).sum()), "nan_rows_old": int(np.isnan(old).any(1).sum()),
            "rows_identical": int((d == 0).sum()), "rows_within_1e-5": int((d < 1e-5).sum()), "max_abs_diff": float(d.max()),
            "median_cosine": float(np.median(cos)), "min_cosine": float(cos.min())}


def compare_vector(new: np.ndarray, old: np.ndarray) -> dict:
    top = lambda a, k: set(np.argsort(-a, kind="stable")[:k])
    return {"spearman": float(spearmanr(new, old)[0]), "max_abs_diff": float(np.abs(new - old).max()),
            "top100_common": len(top(new, 100) & top(old, 100)), "top1000_common": len(top(new, 1000) & top(old, 1000))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy", required=True, help="saved-run archive directory (contains features/, runs_ext/, trainsets/)")
    ap.add_argument("--work", default="work", help="workspace of the run to compare")
    ap.add_argument("--out", default="work/legacy_comparison")
    args = ap.parse_args()
    leg, work, out = Path(args.legacy), Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. library features
    rows = []
    for f in FEATURES:
        new = np.load(work / "features" / f"{f}.npy", mmap_mode="r")[:N]
        old = np.load(leg / "features" / "test" / f"{f}.npy", mmap_mode="r")
        if new.shape != old.shape:
            rows.append({"stage": "library features", "item": f, "note": f"shape {new.shape} vs {old.shape}"})
            continue
        r = {"stage": "library features", "item": f}
        for lo in range(0, N, 40000):                                   # chunked, large matrices
            c = compare_matrix(np.asarray(new[lo : lo + 40000]), np.asarray(old[lo : lo + 40000]))
            for k in ("rows", "rows_compared", "nan_rows_new", "nan_rows_old", "rows_identical", "rows_within_1e-5"):
                r[k] = r.get(k, 0) + c[k]
            r["max_abs_diff"] = max(r.get("max_abs_diff", 0.0), c["max_abs_diff"])
            r["min_cosine"] = min(r.get("min_cosine", 1.0), c["min_cosine"])
        rows.append(r)
        print(r, flush=True)

    # 2. training-set features (rows matched by SMILES)
    comp = pd.read_csv(work / "compounds.csv")
    row_of = pd.Series(np.arange(len(comp)), index=comp.SMILES)
    for tag, csv, fdir in [("DEL-ML training table", "v4x5.csv", "train_v4x5"), ("NDAL training table", "nd.csv", "train_nd")]:
        smiles = pd.read_csv(leg / "trainsets" / csv).SMILES
        idx = row_of.reindex(smiles).to_numpy()
        assert not np.isnan(idx).any(), f"{int(np.isnan(idx).sum())} training SMILES of {csv} are not in the compound table"
        idx = idx.astype(int)
        for f in FEATURES:
            old = np.load(leg / "features" / fdir / f"{f}.npy")
            new = np.load(work / "features" / f"{f}.npy", mmap_mode="r")[idx]
            r = {"stage": f"training features, {tag}", "item": f, **compare_matrix(np.asarray(new), np.asarray(old))}
            rows.append(r)
            print(r, flush=True)

    # 3. predictions
    cd = {}
    for suf in ("", "_extra", "_ajepa"):
        cd.update({k: v for k, v in np.load(leg / "runs_ext" / "strict" / "fits" / f"v4x5_w5{suf}" / "f-1.npz").items() if k.count("|") == 2})
    for key, old in sorted(cd.items()):
        g, f, a = key.split("|")
        p = work / "preds" / "delml" / f"{g}__{f}__{a}.npy"
        if p.exists():
            rows.append({"stage": "DEL-ML tree models", "item": key, **compare_vector(np.load(p), old)})
    F = dict(np.load(leg / "runs_ext" / "xdom" / "nd_ALN_final_f0.npz"))
    for key, old in sorted(F.items()):
        if not key.endswith("|test"):
            continue
        g, f, a = key[:-5].split("|")
        p = work / "preds" / "ndal" / f"{g}__{f}__{a}.npy"
        if p.exists():
            rows.append({"stage": "NDAL tree models", "item": key[:-5], **compare_vector(np.load(p), old)})
    for f in ["monroe", "minimol", "sand", "chemeleon", "rdkit_physchem", "avalon", "fcfp4", "atomjepa"]:
        p = work / "preds" / "kumo" / f"{f}.npy"
        if p.exists():
            rows.append({"stage": "Kumo Tabular", "item": f, **compare_vector(np.load(p), np.load(leg / "runs_ext" / "del5" / "kumo" / f"{f}__f-1_test.npy"))})
    df = pd.DataFrame(rows)
    df.to_csv(out / "comparison.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 40)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
