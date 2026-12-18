#!/usr/bin/env python3
"""Reject unsafe in-place CUDA package migrations using only installed metadata."""
import argparse
import csv
from importlib.metadata import distributions
from pathlib import Path
import re


def check(prefix):
    prefix = Path(prefix).resolve()
    sites = list(prefix.glob("lib/python*/site-packages"))
    if not sites:
        raise ValueError(f"Cannot inspect the existing environment: {prefix}")
    owners, unsupported = {}, []
    for dist in distributions(path=[str(path) for path in sites]):
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
        if name.startswith("nvidia-") and not name.endswith("-cu12"):
            unsupported.append(name)
        record = dist.read_text("RECORD")
        if record is None and (name == "torch" or name.startswith(("nvidia-", "cuda-"))):
            raise ValueError(f"Missing CUDA ownership RECORD for {name} in {prefix}")
        for row in csv.reader((record or "").splitlines()):
            if len(row) < 2:
                continue
            rel, digest = row[:2]
            if rel.startswith(("nvidia/", "cuda/")) or (rel.startswith("torch/lib/") and ".so" in rel):
                path = str(Path(dist.locate_file(rel)).resolve())
                owners.setdefault(path, []).append((name, digest))
    if unsupported:
        raise ValueError(f"Unsafe CUDA package migration in {prefix}: {', '.join(sorted(unsupported))}")
    for path, records in owners.items():
        if len(records) > 1 and (any(not digest for _, digest in records) or len({digest for _, digest in records}) > 1):
            raise ValueError(f"Conflicting CUDA RECORD owners for {path}: {', '.join(name for name, _ in records)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    args = parser.parse_args()
    try:
        check(args.prefix)
    except ValueError as exc:
        parser.exit(1, f"{exc}\nUse a fresh checkout for setup and keep this environment intact; do not sync it in place.\n")


if __name__ == "__main__":
    main()
