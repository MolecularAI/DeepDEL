"""Which job does a YAML file describe: ``training`` or ``inference``?

The ``job`` key of the file decides (``scripts/run.sh`` reads it and starts the right chain):

``job: training``   fit the models on the challenge data and score the Enamine test library (``configs/default.yaml``; keys: ``mode``, ``paths``, ...).
``job: inference``  score your own SMILES library with models fitted on the training data of a finished training job (``configs/score.yaml``).

Not to be confused with ``mode`` of a training file (``exact`` or ``rederive``: how the training tables are made).
A file without ``job`` is accepted only if it is clearly a training file (the files written before this key existed).
"""
from __future__ import annotations

from pathlib import Path

import yaml

JOBS = ("training", "inference")


def job_type(path: str | Path) -> str:
    """The job type of a YAML file, checked for obvious mix-ups (an inference file that says ``training`` or the reverse)."""
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: not a YAML mapping")
    looks_inference = isinstance(data.get("library"), str) or "n_select" in data
    looks_training = "paths" in data or "delml" in data or "mode" in data
    job = data.get("job")
    if job is None:                                  # files written before the `job` key existed are training files
        if looks_training and not looks_inference:
            return "training"
        raise SystemExit(f"{path}: add `job: training` or `job: inference` to say what this file describes")
    if job not in JOBS:
        raise SystemExit(f"{path}: `job` must be one of {', '.join(JOBS)}, got {job!r}")
    if job == "training" and looks_inference and not looks_training:
        raise SystemExit(f"{path}: says `job: training` but has the keys of an inference job (library, n_select, ...); use `job: inference`")
    if job == "inference" and looks_training and not looks_inference:
        raise SystemExit(f"{path}: says `job: inference` but has the keys of a training job (paths, mode, ...); use `job: training`")
    return job
