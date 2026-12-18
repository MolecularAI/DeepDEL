"""Import embedding matrices from a saved-run archive into a prepared workspace.

    python scripts/import_legacy_features.py --legacy /path/to/saved-run --work work_legacy

Reuses the reference embedding arrays without recomputing them. The workspace must already contain ``compounds.csv``
(``pgk2delml prepare``). Each compound uses the first valid embedding in this order: test library, validation library, NDAL training table,
DEL-ML training table. Fingerprints are not imported; compute them for the workspace with ``pgk2delml features``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EMBEDDINGS = ["monroe", "minimol", "sand", "chemeleon", "atomjepa"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy", required=True, help="saved-run archive directory")
    ap.add_argument("--work", required=True)
    ap.add_argument("--only", nargs="*", help="import only these embeddings")
    args = ap.parse_args()
    leg, work = Path(args.legacy), Path(args.work)
    comp = pd.read_csv(work / "compounds.csv")
    sources = [  # (name, SMILES of its rows, feature directory)
        ("test library", pd.read_csv(leg / "features" / "test_ids.csv").SMILES, leg / "features" / "test"),
        ("validation library", pd.read_csv(leg / "features" / "validation_ids.csv").SMILES, leg / "features" / "validation"),
        ("NDAL training table", pd.read_csv(leg / "trainsets" / "ndl_f0.csv").SMILES, leg / "features" / "train_ndl_f0"),
        ("DEL-ML training table", pd.read_csv(leg / "trainsets" / "v4x5.csv").SMILES, leg / "features" / "train_v4x5"),
    ]
    (work / "features").mkdir(exist_ok=True)
    for name in (args.only or EMBEDDINGS):
        out = None
        origin = np.full(len(comp), -1, dtype=int)
        for s, (sname, smiles, fdir) in enumerate(sources):
            M = np.load(fdir / f"{name}.npy", mmap_mode="r")
            assert len(M) == len(smiles), f"{sname}/{name}: {len(M)} rows for {len(smiles)} SMILES"
            if out is None:
                out = np.full((len(comp), M.shape[1]), np.nan, dtype=np.float32)
            first = pd.Series(np.arange(len(smiles)), index=smiles.values)
            first = first[~first.index.duplicated()]                      # first occurrence when a source table repeats rows
            hit = comp.SMILES.map(first)
            take = hit.notna().to_numpy() & (origin < 0)
            vals = np.asarray(M[hit[take].astype(int).to_numpy()], dtype=np.float32)
            have = ~np.isnan(vals).any(1)              # a saved row without embedding does not count: the next source may have it
            idx = np.where(take)[0][have]
            out[idx] = vals[have]
            origin[idx] = s
        np.save(work / "features" / f"{name}.npy", out)
        covered = (origin >= 0).sum()
        print(f"{name}: {out.shape}, rows from saved artifacts {covered}/{len(comp)} "
              f"({', '.join(f'{sources[s][0]} {int((origin == s).sum())}' for s in range(len(sources)))}), "
              f"without any saved embedding {int((origin < 0).sum())}, NaN rows {int(np.isnan(out).any(1).sum())}")


if __name__ == "__main__":
    main()
