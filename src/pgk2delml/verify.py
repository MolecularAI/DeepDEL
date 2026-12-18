"""Check the score file against a reference ranking or an expected file digest."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compare_submissions(new_path: str | Path, reference_path: str | Path) -> dict:
    """Overlap of the selected 50, rank agreement of the scores and agreement of the top of the ranking."""
    new = pd.read_csv(new_path).set_index("CatalogID")
    ref = pd.read_csv(reference_path).set_index("CatalogID").reindex(new.index)
    sel_new, sel_ref = set(new.index[new.Sel_50 == 1]), set(ref.index[ref.Sel_50 == 1])
    free = (ref.Score > 0) & (ref.Score < 1) & (new.Score > 0) & (new.Score < 1)       # AL-labelled compounds are fixed at 0 / 1
    out = {
        "n_compounds": int(len(new)),
        "selected_overlap": len(sel_new & sel_ref),
        "selected_only_in_new": sorted(sel_new - sel_ref),
        "selected_only_in_reference": sorted(sel_ref - sel_new),
        "spearman_scores_unlabelled": float(spearmanr(new.Score[free], ref.Score[free])[0]),
    }
    for k in (50, 1000, 10000):
        a = set(new.Score[free].nlargest(k).index)
        b = set(ref.Score[free].nlargest(k).index)
        out[f"top{k}_overlap"] = len(a & b)
    return out


def check_sha256(path: str | Path, expected: str) -> str:
    """Return the score file's digest or raise on invalid or mismatching bytes."""
    if re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None:
        raise ValueError("expected SHA-256 must contain 64 hexadecimal digits")
    with Path(path).open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected.lower():
        raise ValueError(f"{path} SHA-256 mismatch: expected {expected}, got {actual}")
    return actual


def main(new_path: str, reference_path: str | None = None, *, expected_sha256: str | None = None) -> None:
    report = {}
    if expected_sha256 is not None:
        report["sha256"] = check_sha256(new_path, expected_sha256)
    if reference_path is not None:
        report.update(compare_submissions(new_path, reference_path))
    print(json.dumps(report, indent=2))
