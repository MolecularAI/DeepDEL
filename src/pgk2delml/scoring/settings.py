"""The YAML file of a scoring run: paths of the inputs and outputs, with defaults that work when the inputs are put where the defaults point."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..config import REPO_ROOT, Workspace, load_config

DEFAULT_SETTINGS = REPO_ROOT / "configs" / "score.yaml"
FEATURES = ["ecfp4", "fcfp4", "avalon", "maccs", "atompair", "rdkit_physchem", "monroe", "minimol", "sand", "chemeleon", "atomjepa"]

# key -> default (paths are relative to the repository root)
DEFAULTS = {
    "library": "data/input/library.csv",        # CSV with one SMILES per row
    "smiles_column": "SMILES",
    "id_column": "ID",                          # column with compound identifiers; row numbers are used when the column is absent
    "docking_scores": None,                     # optional CSV, which can be the library itself
    "docking_column": "CNN_VS",
    "n_select": 100,                            # number of compounds to select
    "delml_fraction": 0.7,                      # share of the selection chosen by DEL-ML (the rest by similarity to the active-learning hits): 35 of 50 in the challenge
    "output": "results/scores.csv",             # every library row with its component scores; the selected compounds are also written to <output>_selected.csv
    "work": "work_score",                       # intermediate files of this run
    "training_workspace": "work",               # finished run of the pipeline (prepare, features, embeddings) that provides the training data
    "config": None,                             # alternative pipeline configuration (default configs/default.yaml)
}


@dataclass(frozen=True)
class Settings:
    library: Path
    smiles_column: str
    id_column: str | None
    n_select: int
    delml_fraction: float
    output: Path
    work: Path
    training_workspace: Path
    config: str | None
    docking_scores: Path | None = None
    docking_column: str = "CNN_VS"

    @property
    def selected_output(self) -> Path:
        return self.output.with_name(self.output.stem + "_selected.csv")

    def training(self, cfg: dict) -> Workspace:
        """Workspace object of the training run (not created if missing)."""
        def resolve(p):
            p = Path(p)
            return p if p.is_absolute() else REPO_ROOT / p
        return Workspace(resolve(cfg["paths"]["raw"]), resolve(cfg["paths"]["reference"]), self.training_workspace)


def _path(value) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def load(path: str | Path | None = None) -> Settings:
    path = Path(path) if path else DEFAULT_SETTINGS
    with open(path) as fh:
        user = yaml.safe_load(fh) or {}
    if user.get("job", "inference") != "inference":
        raise SystemExit(f"{path}: `job: {user['job']}` is a training job; this command scores a library (`job: inference`). Use scripts/run.sh {path}")
    user.pop("job", None)
    unknown = sorted(set(user) - set(DEFAULTS))
    if unknown:
        raise SystemExit(f"{path}: unknown key(s) {unknown}; allowed keys: {sorted(DEFAULTS)}")
    v = {**DEFAULTS, **user}
    n_select, frac = v["n_select"], v["delml_fraction"]
    if not isinstance(n_select, int) or isinstance(n_select, bool) or n_select < 2:
        raise SystemExit(f"{path}: n_select must be an integer of at least 2, got {n_select!r}")
    if not isinstance(frac, (int, float)) or not 0 < frac <= 1:
        raise SystemExit(f"{path}: delml_fraction must be in (0, 1], got {frac!r}")
    if v["docking_scores"] in (None, "") and v["docking_column"] is None:
        v["docking_column"] = DEFAULTS["docking_column"]
    if not isinstance(v["docking_column"], str) or not v["docking_column"].strip():
        raise SystemExit(f"{path}: docking_column must be a nonempty column name")
    return Settings(
        docking_scores=None if v["docking_scores"] in (None, "") else _path(v["docking_scores"]),
        docking_column=v["docking_column"],
        library=_path(v["library"]), smiles_column=str(v["smiles_column"]), id_column=None if v["id_column"] in (None, "") else str(v["id_column"]),
        n_select=n_select, delml_fraction=float(frac), output=_path(v["output"]), work=_path(v["work"]),
        training_workspace=_path(v["training_workspace"]), config=None if v["config"] in (None, "") else str(v["config"]),
    )


def check_paths(s: Settings) -> None:
    """Reject aliases before creating a query workspace or writing either result."""
    train = s.training_workspace.resolve()
    if s.work.resolve() == train:
        raise SystemExit("Use a separate work directory for inference and training_workspace")
    inputs = [s.library, s.training_workspace / "compounds.csv"]
    if s.docking_scores is not None:
        inputs.append(s.docking_scores)
    if s.config:
        inputs.append(Path(s.config))
    outputs = [s.work / name for name in ("compounds.csv", "library.csv", "library_summary.json")]
    for target in [*outputs, s.output, s.selected_output]:
        dest = target.resolve()
        if dest.is_relative_to(train) or any(
            dest == src.resolve() or (target.exists() and src.exists() and target.samefile(src))
            for src in inputs
        ):
            raise SystemExit(f"Unsafe inference output {target}: would overwrite an input or training file")
        inputs.append(target)


def _check_training(ws: Workspace, cfg: dict) -> None:
    """Check training tables and feature provenance once, before scheduling."""
    import numpy as np
    import pandas as pd

    from .. import features

    compounds = pd.read_csv(ws.compounds, usecols=["SMILES"])
    rows = len(compounds)
    if not rows:
        raise ValueError(f"empty compound table: {ws.compounds}")
    for name in ("delml", "ndal"):
        path = ws.work / "tables" / f"training_{name}.csv"
        table = pd.read_csv(path)
        columns = {"SMILES", "label", "source"} if name == "delml" else {"SMILES", "label"}
        if table.empty or not columns.issubset(table):
            raise ValueError(f"{path}: expected training rows with columns {sorted(columns)}")
        if not table.label.isin([0, 1]).all() or not table.SMILES.isin(compounds.SMILES).all():
            raise ValueError(f"{path}: expected binary labels and SMILES from {ws.compounds}")
    for name in FEATURES:
        path = ws.work / "features" / f"{name}.npy"
        try:
            matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        except (EOFError, ValueError, OSError) as exc:
            raise ValueError(f"cannot read {path}: {exc}") from exc
        if not isinstance(matrix, np.ndarray) or matrix.ndim != 2 or matrix.shape[0] != rows or not matrix.shape[1]:
            raise ValueError(f"{path}: expected a nonempty matrix with one row per compound ({rows})")
        # Apply the same digest, compound-order and profile checks as fit, without
        # materializing the training matrix as float32.
        features.load(ws, name, rows=np.empty(0, dtype=int), cfg=cfg)


def check_inputs(s: Settings, need_library: bool = True, *, preflight: bool = True) -> dict:
    """Validate paths for each stage and check training artifacts at preflight."""
    from .. import cache, io

    check_paths(s)
    try:
        cfg = load_config(s.config)
        missing_keys = {"library", "stage1", "delml", "ndal", "al", "selection", "n_jobs", "seed"} - cfg.keys()
        if cfg.get("job", "training") != "training":
            raise ValueError("expected a training pipeline YAML")
        if missing_keys:
            raise ValueError(f"missing training settings: {sorted(missing_keys)}")
        ws = s.training(cfg)
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Cannot load training config {s.config}: {exc}") from exc
    problems = []
    if need_library and not s.library.is_file():
        problems.append(f"library not found: {s.library}\n    put your SMILES file there or set `library:` in the settings file")
    if s.docking_scores is not None and not s.docking_scores.is_file():
        problems.append(f"docking_scores file not found: {s.docking_scores}")
    files = [ws.compounds, ws.work / "tables/training_delml.csv", ws.work / "tables/training_ndal.csv",
             *(ws.work / "features" / f"{name}.npy" for name in FEATURES)]
    missing = [str(p.relative_to(ws.work)) for p in files if not p.is_file()]
    if missing:
        problems.append(f"training workspace {ws.work} is missing {', '.join(missing)}\n"
                        "    run scripts/submit_all.sh or set training_workspace to a finished run")
    for path in (ws.raw / io.LIBRARY_ZIP, ws.raw / io.AL_FILE, ws.reference / "al_smiles_corrections.csv",
                 ws.reference / "external_references.csv", ws.reference / "ndal_decoys.csv"):
        if not path.is_file():
            problems.append(f"missing training input: {path}")
    if problems:
        raise SystemExit("Cannot start:\n  - " + "\n  - ".join(problems))
    if preflight:
        if need_library and s.docking_scores is not None:
            from .library import read_docking_scores, read_input

            read_docking_scores(s, read_input(s.library, s.smiles_column, s.id_column))
        try:
            _check_training(ws, cfg)
        except (OSError, ValueError, KeyError, cache.CacheMismatch) as exc:
            raise SystemExit(f"Invalid training workspace {ws.work}: {exc}") from exc
    return cfg


def scoring_config(cfg: dict, s: Settings, n_compounds: int) -> dict:
    """Pipeline configuration for this run: selection size from the settings, pool sizes scaled to the library size.

    The shortlist and clustering pools of the challenge (for example the top 8,200 by NDAL) were chosen for 184,632 compounds; they are scaled in proportion
    to the size of your library, with floors, and never exceed it.
    """
    c = copy.deepcopy(cfg)
    n_dl = min(s.n_select, max(1, round(s.n_select * s.delml_fraction)))
    n_sim = s.n_select - n_dl
    scale = n_compounds / cfg["library"]["n_test"]
    st, sel = c["stage1"], c["selection"]
    floors = {"ndal_top": 400, "ext_top": 100, "al_similarity_top": 100}
    if s.docking_scores is not None and st["docking_top"] > 0:
        floors["docking_top"] = 100
    else:
        st["docking_top"] = 0
    for k, floor in floors.items():
        st[k] = int(min(n_compounds, max(floor, round(cfg["stage1"][k] * scale))))
    sel["n_total"], sel["n_delml_slots"] = s.n_select, n_dl
    sel["delml_cluster_pool"] = int(min(n_compounds, max(200, 10 * n_dl, round(cfg["selection"]["delml_cluster_pool"] * scale))))
    sel["similarity_slot_candidates"] = int(min(n_compounds, max(300, 20 * n_sim, round(cfg["selection"]["similarity_slot_candidates"] * scale))))
    return c
