"""Feature store: one ``.npy`` matrix per feature, row-aligned with ``work/compounds.csv``.

Fingerprints and descriptors are computed here (RDKit). Pretrained embeddings (Monroe, MiniMol, SAND,
CheMeleon, Atom-JEPA) are produced by ``pgk2delml.embeddings`` in their own environments and written
to the same location, so the rest of the pipeline reads every feature the same way.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import cache, chem, compounds
from .config import Workspace


@cache.read_operation
def build_fingerprints(ws: Workspace, names: list[str], n_jobs: int = 8, force: bool = False) -> None:
    """Compute fingerprints, reusing only outputs with matching content provenance."""
    comp = compounds.load(ws)
    smiles = comp.SMILES.tolist()
    for name in names:
        path = ws.features(name)
        identity = {"kind": "fingerprint", "feature": name, "compounds": cache.file_hash(ws.compounds),
                    "recipe": cache.source_identity(__file__, chem.__file__),
                    "software": cache.software("rdkit", "numpy")}
        if path.exists() and not force:
            cache.validate(path, identity, rows=len(smiles))
            continue
        X = chem.compute_fingerprints(name, smiles, n_jobs=n_jobs)
        cache.save(path, X.astype(np.uint8 if chem.FEATURE_KIND[name] == "bin" else np.float32), identity, rows=len(smiles))
        print(f"features: {name} {X.shape}", flush=True)


def load(ws: Workspace, name: str, rows: np.ndarray | None = None, *, cfg: dict | None = None) -> np.ndarray:
    """Feature matrix as float32 (optionally only ``rows``). ``a+b`` concatenates features column-wise."""
    mats = []
    for part in name.split("+"):
        path = ws.features(part)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run `pgk2delml features` / `pgk2delml embeddings` first")
        # Legacy imported arrays are inputs without a provenance claim. Generated
        # arrays carry a manifest, which must still match the current row table.
        from .reproducibility import strict_enabled

        required = Path(str(path) + ".cache-required.json").exists() or strict_enabled(cfg)
        if required or cache.manifest_path(path).exists():
            data = cache.validate(path)
            if data["identity"].get("compounds") != cache.file_hash(ws.compounds):
                cache._fail(path, "ordered compounds table differs")
            if strict_enabled(cfg) and data["identity"].get("kind") == "embedding":
                from .embeddings import encoders
                producer = data["identity"].get("runtime", {}).get("profile", {})
                if producer.get("profile") != "strict":
                    cache._fail(path, "strict consumer requires a strict embedding producer")
                if data["identity"].get("options") != encoders.options(part, cfg):
                    cache._fail(path, "embedding options differ from the requested profile")
        M = np.load(path, mmap_mode="r", allow_pickle=False)
        mats.append(np.asarray(M if rows is None else M[rows], dtype=np.float32))
    return mats[0] if len(mats) == 1 else np.hstack(mats)


def kind(name: str) -> str:
    """'bin', 'count' or 'cont' (a concatenation is 'cont' if any part is continuous)."""
    kinds = {chem.FEATURE_KIND[p] for p in name.split("+")}
    return "bin" if kinds == {"bin"} else ("cont" if "cont" in kinds else "count")
