"""Cheminformatics helpers: canonicalisation, fingerprints, Tanimoto and Butina clustering.

Fingerprint definitions (radius, size, invariants) are fixed here because the trained models
depend on them; they match the ones used for the submitted ranking.
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np

# Feature names -> (kind, dimension). kind: "bin" (0/1 bits), "count", "cont" (continuous).
FINGERPRINTS = {
    "ecfp4": ("bin", 2048),      # Morgan radius 2, 2048 bits
    "fcfp4": ("bin", 2048),      # Morgan radius 2 with feature invariants
    "avalon": ("bin", 1024),
    "maccs": ("bin", 167),
    "atompair": ("count", 2048),  # atom-pair counts, 2048 bins
    "rdkit_physchem": ("cont", None),  # all RDKit 2D descriptors (dimension depends on the RDKit version)
}
EMBEDDINGS = {"monroe": 720, "minimol": 512, "sand": 512, "chemeleon": 2048, "atomjepa": 768}
FEATURE_KIND = {**{k: v[0] for k, v in FINGERPRINTS.items()}, **{k: "cont" for k in EMBEDDINGS}}


def _quiet_rdkit():
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def _canon_chunk(smiles: list[str]) -> list[str | None]:
    from rdkit import Chem

    _quiet_rdkit()
    return [(Chem.MolToSmiles(m) if (m := Chem.MolFromSmiles(s)) else None) for s in smiles]


def canonicalize(smiles: list[str], n_jobs: int = 8, chunk: int = 5000) -> list[str | None]:
    """RDKit canonical SMILES (``None`` where the input cannot be parsed)."""
    parts = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    with Pool(n_jobs) as pool:
        return [c for part in pool.map(_canon_chunk, parts) for c in part]


def _fp_chunk(args: tuple[str, list[str]]) -> np.ndarray:
    kind, smiles = args
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, MACCSkeys
    from rdkit.Chem import rdFingerprintGenerator as G

    _quiet_rdkit()
    gen = None
    if kind == "ecfp4":
        gen = G.GetMorganGenerator(radius=2, fpSize=2048)
    elif kind == "fcfp4":
        gen = G.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=G.GetMorganFeatureAtomInvGen())
    elif kind == "atompair":
        gen = G.GetAtomPairGenerator(fpSize=2048)
    elif kind == "avalon":
        from rdkit.Avalon import pyAvalonTools
    if kind == "rdkit_physchem":
        funcs = Descriptors._descList
        dim = len(funcs)
    else:
        dim = FINGERPRINTS[kind][1]
    out = np.zeros((len(smiles), dim), dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        if kind in ("ecfp4", "fcfp4"):
            out[i] = gen.GetFingerprintAsNumPy(mol)
        elif kind == "atompair":
            out[i] = gen.GetCountFingerprintAsNumPy(mol)
        elif kind == "avalon":
            arr = np.zeros(1024)
            DataStructs.ConvertToNumpyArray(pyAvalonTools.GetAvalonFP(mol, 1024), arr)
            out[i] = arr
        elif kind == "maccs":
            arr = np.zeros(167)
            DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), arr)
            out[i] = arr
        else:  # rdkit_physchem
            row = []
            for _, fn in funcs:
                try:
                    row.append(fn(mol))
                except Exception:  # a few descriptors fail on unusual molecules
                    row.append(np.nan)
            out[i] = np.nan_to_num(np.clip(np.array(row, dtype=np.float64), -1e6, 1e6), nan=0.0)
    return out


def compute_fingerprints(kind: str, smiles: list[str], n_jobs: int = 8, chunk: int = 2000) -> np.ndarray:
    """Compute one fingerprint / descriptor matrix (float32, rows follow ``smiles``)."""
    if kind not in FINGERPRINTS:
        raise ValueError(f"unknown fingerprint {kind!r}; choose from {sorted(FINGERPRINTS)}")
    parts = [(kind, smiles[i : i + chunk]) for i in range(0, len(smiles), chunk)]
    with Pool(n_jobs) as pool:
        return np.vstack(pool.map(_fp_chunk, parts))


def tanimoto(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Tanimoto similarity between the rows of two binary matrices."""
    a = a.astype(np.float32)
    b = a if b is None else b.astype(np.float32)
    inter = a @ b.T
    return inter / (a.sum(1)[:, None] + b.sum(1)[None, :] - inter + 1e-9)


def butina_clusters(bits: np.ndarray, threshold: float) -> dict[int, list[int]]:
    """Greedy Butina clustering on ECFP4 Tanimoto similarity.

    The row with the most neighbours (similarity >= ``threshold``) becomes a centre and takes all of
    its still-unassigned neighbours; repeat. Ties in neighbour count are broken by row order (stable),
    so with rows sorted by score the best-ranked compound of a tie leads its cluster. Members of each
    cluster are returned in row order.
    """
    near = tanimoto(bits) >= threshold
    label = -np.ones(len(bits), dtype=int)
    degree = near.sum(1)
    n_clusters = 0
    for i in np.argsort(-degree, kind="stable"):
        if label[i] >= 0:
            continue
        members = np.where(near[i] & (label < 0))[0]
        label[members] = n_clusters
        label[i] = n_clusters
        n_clusters += 1
    clusters: dict[int, list[int]] = {}
    for row, c in enumerate(label):
        clusters.setdefault(int(c), []).append(row)
    return clusters


def rank_percentile(values: np.ndarray) -> np.ndarray:
    """Percentile rank in (0, 1]; 1 = highest value, ties share the average rank."""
    import pandas as pd

    return pd.Series(np.asarray(values, dtype=float)).rank(pct=True).to_numpy()
