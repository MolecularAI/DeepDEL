"""Configuration loading and the on-disk workspace layout."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    """Read a YAML configuration (default: ``configs/default.yaml``)."""
    path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["_path"] = str(path)
    return cfg


@dataclass(frozen=True)
class Workspace:
    """Resolved directories of one pipeline run."""

    raw: Path
    reference: Path
    work: Path

    @classmethod
    def from_config(cls, cfg: dict) -> "Workspace":
        def resolve(p: str) -> Path:
            p = Path(p)
            return p if p.is_absolute() else REPO_ROOT / p

        ws = cls(resolve(cfg["paths"]["raw"]), resolve(cfg["paths"]["reference"]), resolve(cfg["paths"]["work"]))
        ws.work.mkdir(parents=True, exist_ok=True)
        return ws

    # --- derived locations -------------------------------------------------
    @property
    def compounds(self) -> Path:
        return self.work / "compounds.csv"

    def features(self, name: str | None = None) -> Path:
        d = self.work / "features"
        d.mkdir(parents=True, exist_ok=True)
        return d if name is None else d / f"{name}.npy"

    def sub(self, name: str) -> Path:
        d = self.work / name
        d.mkdir(parents=True, exist_ok=True)
        return d
