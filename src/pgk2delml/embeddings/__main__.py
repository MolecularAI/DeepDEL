"""Command line entry: ``python -m pgk2delml.embeddings <model> --work work``."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .. import cache as provenance, reproducibility
from ..config import load_config
from . import encoders

CHUNK = 5000


@provenance.read_operation
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=sorted(encoders.ENCODERS))
    ap.add_argument("--work", default="work", help="workspace directory containing compounds.csv")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--config", help="training YAML supplying the reproducibility profile")
    ap.add_argument("--force", action="store_true", help="replace this model's cached chunks and output")
    args = ap.parse_args(argv)
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    cfg = load_config(args.config)
    reproducibility.configure(cfg)
    work = Path(args.work)
    comp = pd.read_csv(work / "compounds.csv")
    smiles = comp.SMILES.tolist()
    out = work / "features" / f"{args.model}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    chunks = work / "features" / f".{args.model}_chunks"
    # Load first: package-managed checkpoints may only exist after the first download.
    encode = encoders.ENCODERS[args.model](args.batch_size, cfg=cfg)
    identity = {"kind": "embedding", "model": args.model,
                "compounds": provenance.file_hash(work / "compounds.csv"),
                "options": encoders.options(args.model, cfg), "runtime": provenance.runtime_identity(cfg),
                "weights": provenance.model_identity(encode), "batch_size": args.batch_size, "chunk": CHUNK,
                "recipe": provenance.source_identity(__file__, encoders.__file__, reproducibility.__file__)}
    if out.exists() and not args.force:
        provenance.validate(out, identity, rows=len(smiles))
        print(f"{args.model}: verified {out}", flush=True)
        return
    binding = chunks / "manifest.json"
    if args.force and chunks.exists():
        shutil.rmtree(chunks)
    if chunks.exists() and any(chunks.iterdir()):
        try:
            import json
            prior = json.loads(binding.read_text())
        except (OSError, ValueError):
            provenance._fail(chunks, "chunks have no valid input binding")
        if prior != identity:
            provenance._fail(chunks, "chunk input/model/runtime provenance differs")
    else:
        chunks.mkdir(parents=True, exist_ok=True)
        provenance.atomic_json(binding, identity)
    parts, failures = [], {}
    for i in range(0, len(smiles), CHUNK):
        f = chunks / f"{i:08d}.npy"
        n = min(CHUNK, len(smiles) - i)
        chunk_identity = {"embedding": provenance.digest(identity), "start": i, "rows": n}
        if f.exists():
            provenance.validate(f, chunk_identity, rows=n)
        else:
            part = np.asarray(encode(smiles[i:i + CHUNK]), dtype=np.float32)
            if part.ndim != 2:
                raise ValueError(f"Encoder returned {part.shape}, expected a feature matrix")
            failed = getattr(encode, "failures", {})
            detail = {str(i + j): failed[s] for j, s in enumerate(smiles[i:i + CHUNK]) if s in failed}
            provenance.save(f, part, chunk_identity, rows=n, metadata={"failures": detail, "nan_rows": np.flatnonzero(provenance.missing_rows(part)).tolist()})
            print(f"{args.model}: {i + n}/{len(smiles)}", flush=True)
        failures.update(provenance.read_manifest(f).get("metadata", {}).get("failures", {}))
        parts.append(np.load(f, mmap_mode="r", allow_pickle=False))
    if not parts:
        raise ValueError("Cannot embed an empty compounds table")
    X = np.vstack(parts)
    missing = provenance.missing_rows(X)
    failed_rows = np.flatnonzero(missing).tolist()
    imputed_rows = []
    if args.model == "atomjepa":
        lib = comp.is_library.to_numpy(dtype=bool)
        bad = missing & lib
        imputed_rows = np.flatnonzero(bad).tolist()
        if bad.any():
            good = lib & ~missing
            if not good.any():
                raise ValueError("No valid library embeddings available for Atom-JEPA mean imputation")
            X[bad] = np.nanmean(X[good], axis=0)
            missing[bad] = False
    provenance.save(out, X, identity, rows=len(smiles), metadata={"failures": failures, "failed_rows": failed_rows, "imputed_rows": imputed_rows,
                                                                       "nan_rows": np.flatnonzero(missing).tolist()})
    # Human-facing metadata describes only a successfully published result.
    provenance.atomic_json(out.with_suffix(".json"), identity)
    print(f"{args.model}: saved {X.shape}, {int(missing.sum())} rows without embedding")


if __name__ == "__main__":
    sys.exit(main())
