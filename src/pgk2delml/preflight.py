"""Verify input bytes before starting a scoring run."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .config import REPO_ROOT, Workspace


DEFAULT_MANIFEST = REPO_ROOT / "configs" / "inputs.sha256"
REDERIVE_INPUT = "data/raw/PGK2_selection.parquet"
DOCKING_INPUT = "data/reference/docking_cnn_vs.csv"


def _read_manifest(path: Path) -> dict[str, str]:
    pins = {}
    for number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or re.fullmatch(r"[0-9a-fA-F]{64}", fields[0]) is None:
            raise ValueError(f"{path}:{number}: expected a SHA-256 digest and an input path")
        digest, name = fields
        name = name.removeprefix("*")
        if re.fullmatch(r"data/(raw|reference)/[^/]+", name) is None or name.rsplit("/", 1)[-1] in {".", ".."}:
            raise ValueError(f"{path}:{number}: use a repository-relative data/raw or data/reference file")
        if name in pins:
            raise ValueError(f"{path}:{number}: duplicate SHA-256 entry for {name}")
        pins[name] = digest.lower()
    return pins


def check_inputs(ws: Workspace, cfg: dict, manifest: str | Path | None = None) -> dict:
    """Check the raw and curated inputs used by the configured scoring workflow.

    A custom manifest replaces the expected hashes while retaining the required
    file list. Paths in it are logical repository paths mapped to the workspace.
    """
    mode = cfg["mode"]
    if mode not in {"exact", "rederive"}:
        raise ValueError(f"invalid scoring mode {mode!r}; expected exact or rederive")
    defaults = _read_manifest(DEFAULT_MANIFEST)
    manifest_path = Path(manifest) if manifest is not None else DEFAULT_MANIFEST
    expected = _read_manifest(manifest_path) if manifest is not None else defaults
    required = [name for name in defaults if name != REDERIVE_INPUT]
    if mode == "rederive":
        required.append(REDERIVE_INPUT)

    directories = {"raw": ws.raw, "reference": ws.reference}
    docking = cfg["stage1"].get("docking_table")
    checked = []
    problems = []
    for name in required:
        _, scope, filename = name.split("/")
        path = Path(docking) if name == DOCKING_INPUT and docking else directories[scope] / filename
        if name not in expected:
            problems.append(f"{name}: missing SHA-256 entry in {manifest_path}")
            continue
        try:
            if not path.is_file():
                problems.append(f"{name}: file missing at {path}")
                continue
            with path.open("rb") as file:
                actual = hashlib.file_digest(file, "sha256").hexdigest()
        except OSError as error:
            problems.append(f"{name}: cannot read {path}: {error}")
            continue
        if actual != expected[name]:
            problems.append(f"{name}: SHA-256 mismatch at {path} (expected {expected[name]}, got {actual})")
            continue
        checked.append({"input": name, "path": str(path), "sha256": actual})

    if problems:
        details = "\n".join(f"  - {problem}" for problem in problems)
        raise ValueError(f"Scoring input validation failed. See data/raw/README.md.\n{details}")
    return {"mode": mode, "manifest": str(manifest_path), "inputs": checked}
