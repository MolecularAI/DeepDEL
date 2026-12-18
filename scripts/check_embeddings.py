"""Smoke test of an embedding environment: embed the first N compounds and compare with a stored feature matrix.

    $PGK2_PY_MONROE scripts/check_embeddings.py monroe [--n 256] [--reference work/features/monroe.npy]

Run it on a GPU node (``slurm/check_embeddings.sbatch``). Without ``--reference`` it only checks shape and the number of NaN rows.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pgk2delml.embeddings import encoders  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=sorted(encoders.ENCODERS))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=128, help="the batch size of the real run")
    ap.add_argument("--min-cosine", type=float, default=0.98, help="pass threshold (Monroe and Atom-JEPA are not bitwise reproducible)")
    ap.add_argument("--repeat", action="store_true", help="embed twice and report the run-to-run difference (determinism)")
    ap.add_argument("--work", default="work")
    ap.add_argument("--reference", help="feature matrix to compare with (default: <work>/features/<model>.npy if it exists)")
    args = ap.parse_args()
    smiles = pd.read_csv(Path(args.work) / "compounds.csv").SMILES.tolist()[: args.n]
    encode = encoders.ENCODERS[args.model](args.batch_size)
    X = np.asarray(encode(smiles), dtype=np.float32)
    if args.repeat:
        Y = np.asarray(encode(smiles), dtype=np.float32)
        print(f"{args.model}: run-to-run max abs diff {np.nanmax(np.abs(X - Y)):.3g}")
    print(f"{args.model}: shape {X.shape}, rows with NaN {int(np.isnan(X).any(1).sum())}")
    ref = Path(args.reference) if args.reference else Path(args.work) / "features" / f"{args.model}.npy"
    if not ref.exists():
        print("no reference matrix, shape check only")
        return 0
    R = np.load(ref, mmap_mode="r")[: args.n].astype(np.float32)
    ok = ~(np.isnan(X).any(1) | np.isnan(R).any(1))
    diff = np.abs(X[ok] - R[ok])
    cos = (X[ok] * R[ok]).sum(1) / (np.linalg.norm(X[ok], axis=1) * np.linalg.norm(R[ok], axis=1) + 1e-12)
    print(f"{args.model}: {int(ok.sum())} comparable rows, max abs diff {diff.max():.3g}, min cosine {cos.min():.6f}")
    return 0 if cos.min() > args.min_cosine else 1


if __name__ == "__main__":
    sys.exit(main())
