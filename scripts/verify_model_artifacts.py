#!/usr/bin/env python3
"""Verify setup checkpoints and configs without importing model packages."""
import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, distribution
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(model, *, root=ROOT, manifest=None):
    root = Path(root)
    manifest = Path(manifest) if manifest is not None else root / "configs/model_artifacts.json"
    spec = json.loads(manifest.read_text())[model]
    if "distribution" in spec:
        try:
            folder = Path(distribution(spec["distribution"]).locate_file(spec["directory"]))
        except PackageNotFoundError as exc:
            raise FileNotFoundError(
                f"{model} package missing; run scripts/setup_envs.sh {model}"
            ) from exc
    else:
        folder = root / spec["directory"]
    for name, expected in spec["files"].items():
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"{model} artifact missing: {path}; run scripts/setup_envs.sh {model}")
        digest = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError(f"{model} SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["monroe", "minimol", "sand", "chemeleon", "atomjepa"])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        folder = verify(args.model, root=args.root)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Verified {args.model} artifacts: {folder}")


if __name__ == "__main__":
    main()
