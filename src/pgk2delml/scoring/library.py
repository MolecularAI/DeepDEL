"""Read the user's SMILES library and turn it into the compound table of the run.

* the SMILES of the input are used **verbatim** for features (conformer-based embeddings depend on atom order);
* compounds are unique by RDKit canonical SMILES: duplicates share the scores of their first occurrence;
* unparsable SMILES get no scores (``status = invalid_smiles``);
* a compound whose canonical SMILES is in the active-learning data keeps its label (1 or 0), is never selected and gets ``Score`` 1 or 0.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import chem, io
from ..config import Workspace
from .settings import Settings, check_paths


def read_input(path: Path, smiles_column: str, id_column: str | None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if smiles_column not in df.columns:
        raise SystemExit(f"column '{smiles_column}' not found in {path}; columns are {list(df.columns)}; set `smiles_column:` in the settings file")
    if id_column and id_column in df.columns:
        ids = df[id_column]
    else:
        if id_column:
            print(f"note: no column '{id_column}' in {path.name}, using row numbers as identifiers")
        ids = pd.Series(np.arange(1, len(df) + 1).astype(str), index=df.index)
    return pd.DataFrame({"ID": ids.to_numpy(), "SMILES": df[smiles_column].to_numpy()})


def read_docking_scores(s: Settings, lib: pd.DataFrame) -> np.ndarray:
    """Align supplied higher-is-better scores with input rows, preserving literal identifiers."""
    path, column = s.docking_scores, s.docking_column
    try:
        columns = pd.read_csv(path, nrows=0).columns
    except pd.errors.EmptyDataError as exc:
        raise SystemExit(f"{path}: empty docking score file") from exc
    if column not in columns:
        raise SystemExit(f"{path}: docking_column '{column}' not found")
    inline = s.library.is_file() and path.samefile(s.library)
    if inline:
        # Row numbers are valid only for the exact library used to prepare this workspace.
        if s.smiles_column not in columns:
            raise SystemExit(f"{path}: missing library column '{s.smiles_column}'")
        keys = [s.smiles_column]
        if s.id_column in columns:
            keys.append(s.id_column)
    else:
        key = next((c for c in (s.id_column, "ID", "CatalogID") if c and c in columns), None)
        if key is None:
            raise SystemExit(f"{path}: docking scores need the library ID column, ID or CatalogID")
        keys = [key]
    if column in keys:
        raise SystemExit(f"{path}: docking_column must be distinct from the identifier and SMILES columns")
    df = pd.read_csv(path, usecols=[*keys, column], dtype=str, keep_default_na=False)
    text = df[column].str.strip()
    missing = text.isin(["", "NA", "NaN", "nan"])
    values = pd.to_numeric(text, errors="coerce").to_numpy(dtype=float)
    if (~missing & ~np.isfinite(values)).any():
        raise SystemExit(f"{path}: '{column}' contains nonnumeric or infinite docking scores")

    if inline:
        if not df[s.smiles_column].equals(lib.SMILES) or (s.id_column in columns and not df[s.id_column].equals(lib.ID)):
            raise SystemExit(f"{path}: docking rows differ from the prepared library. Check the IDs, SMILES and row order.")
    else:
        for ids in (df[key], lib.ID):
            if ids.str.strip().eq("").any() or not ids.is_unique:
                raise SystemExit(f"{path}: separate docking scores require unique, nonempty IDs in both files")
        values = pd.Series(values, index=df[key]).reindex(lib.ID).to_numpy()
    if not np.isfinite(values).any():
        raise SystemExit(f"{path}: no finite docking scores matched the library")
    return values


def al_label_of(ws: Workspace, n_jobs: int) -> pd.Series:
    """Active-learning label (1 or 0) by canonical SMILES."""
    al = io.read_active_learning(ws)
    al["canonical"] = chem.canonicalize(al.SMILES.tolist(), n_jobs)
    return al.dropna(subset=["canonical"]).drop_duplicates("canonical").set_index("canonical").Label


def prepare(s: Settings, n_jobs: int = 8, label_of: pd.Series | None = None) -> pd.DataFrame:
    check_paths(s)
    lib = read_input(s.library, s.smiles_column, s.id_column)
    lib["canonical"] = chem.canonicalize(lib.SMILES.tolist(), n_jobs)
    valid = lib.canonical.notna()
    first = lib[valid].drop_duplicates("canonical")
    comp = pd.DataFrame({"SMILES": first.SMILES.to_numpy(), "canonical": first.canonical.to_numpy()})
    comp["is_library"] = True                       # the embedding runners fill failed library compounds with the mean vector
    row_of = pd.Series(np.arange(len(comp)), index=comp.canonical)
    lib["compound_row"] = lib.canonical.map(row_of).fillna(-1).astype(int)
    lib["status"] = np.where(~valid, "invalid_smiles", np.where(lib.duplicated("canonical") & valid, "duplicate", "ok"))
    labels = label_of if label_of is not None else pd.Series(dtype=float)
    comp["AL_label"] = comp.canonical.map(labels)
    lib["AL_label"] = lib.canonical.map(labels)
    s.work.mkdir(parents=True, exist_ok=True)
    comp.to_csv(s.work / "compounds.csv", index=False)
    lib.to_csv(s.work / "library.csv", index=False)
    meta = {"input_rows": len(lib), "unique_compounds": len(comp), "invalid_smiles": int((~valid).sum()),
            "duplicates": int((lib.status == "duplicate").sum()), "active_learning_labelled": int(comp.AL_label.notna().sum())}
    (s.work / "library_summary.json").write_text(json.dumps(meta, indent=2))
    print("library:", json.dumps(meta))
    return lib
