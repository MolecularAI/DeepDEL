"""Process-scoped numerical profile and seed plan for a fixed software/hardware stack."""
from __future__ import annotations

import os
import random

import numpy as np

_SEEDS = {"global": 0, "tree": 0, "monroe_conformer": 42, "atomjepa_conformer": 42,
          "kumo_context": 0, "kumo_orientation": 0, "kumo_run_start": 1}


def resolve(cfg: dict | None = None) -> dict:
    """Normalize a pipeline configuration; absent configuration preserves legacy behavior."""
    cfg = cfg or {}
    raw = cfg.get("reproducibility", {})
    unknown = set(raw) - {"profile", "seeds", "device", "atomjepa_n_conformers", "atomjepa_checkpoint"}
    if unknown:
        raise ValueError(f"unknown reproducibility options: {sorted(unknown)}")
    profile = raw.get("profile", "legacy")
    if profile not in {"legacy", "strict"}:
        raise ValueError("reproducibility.profile must be 'legacy' or 'strict'")
    seeds = {**_SEEDS, "tree": cfg.get("seed", 0)}
    overrides = raw.get("seeds", {})
    if set(overrides) - set(seeds):
        raise ValueError(f"unknown reproducibility seeds: {sorted(set(overrides) - set(seeds))}")
    seeds.update(overrides)
    for name, value in seeds.items():
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**31:
            raise ValueError(f"reproducibility seed {name} must be an integer in [0, 2**31)")
    n_conf = raw.get("atomjepa_n_conformers", 1)
    if isinstance(n_conf, bool) or not isinstance(n_conf, int) or n_conf < 1:
        raise ValueError("reproducibility.atomjepa_n_conformers must be a positive integer")
    device = raw.get("device", "auto")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("reproducibility.device must be 'auto', 'cpu' or 'cuda'")
    return {"profile": profile, "seeds": seeds, "device": device, "atomjepa_n_conformers": n_conf,
            "atomjepa_checkpoint": raw.get("atomjepa_checkpoint")}


def strict_enabled(cfg: dict | None = None) -> bool:
    return resolve(cfg)["profile"] == "strict"


def seed_plan(cfg: dict | None = None) -> dict:
    return resolve(cfg)["seeds"]


def device(cfg: dict | None = None) -> str:
    import torch

    requested = resolve(cfg)["device"]
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA device is unavailable")
    return ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested


def configure(cfg: dict | None = None) -> dict:
    """Set pre-import environment and CPU RNGs without initializing CUDA."""
    opts = resolve(cfg)
    if opts["profile"] == "strict":
        existing = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if existing not in (None, ":4096:8"):
            raise RuntimeError("strict profile requires CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        random.seed(opts["seeds"]["global"])
        np.random.seed(opts["seeds"]["global"])
    return opts


_TORCH_PROFILE = None


def torch_setup(cfg: dict | None = None, *, deterministic: bool = False) -> None:
    """Apply before model imports/CUDA. Unsupported deterministic ops fail loudly.

    Profiles are process scoped: a fresh process is required to switch execution
    modes. Strict reproducibility is limited to a fixed runtime and device.
    """
    global _TORCH_PROFILE
    opts = configure(cfg)
    enabled = opts["profile"] == "strict" or deterministic
    if _TORCH_PROFILE is not None:
        if _TORCH_PROFILE != (enabled, opts["seeds"]["global"]):
            raise RuntimeError("changing numerical profiles/seeds requires a fresh process")
        return
    if not enabled:
        return
    existing = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if existing not in (None, ":4096:8"):
        raise RuntimeError("deterministic runtime requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("configure deterministic runtime before CUDA initialization in a fresh process")
    torch.manual_seed(opts["seeds"]["global"])
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    _TORCH_PROFILE = (enabled, opts["seeds"]["global"])
