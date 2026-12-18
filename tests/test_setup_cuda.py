"""An existing mixed CUDA installation must be rejected before uv can modify it."""
import importlib.util
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "scripts/check_cuda_packages.py"
spec = importlib.util.spec_from_file_location("check_cuda_packages", MODULE)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def distribution(prefix, name, digest="sha256=fixture"):
    site = prefix / "lib/python3.12/site-packages"
    info = site / f"{name}-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    (info / "RECORD").write_text(f"nvidia/shared.so,{digest},1\n")


def test_exclusive_cuda12_owner_is_safe_to_sync(tmp_path):
    distribution(tmp_path, "nvidia-cublas-cu12")
    guard.check(tmp_path)


def test_mixed_cuda_owners_stop_before_sync(tmp_path):
    distribution(tmp_path, "nvidia-cublas-cu12")
    distribution(tmp_path, "nvidia-cublas")
    with pytest.raises(ValueError, match="Unsafe CUDA package migration"):
        guard.check(tmp_path)


def test_conflicting_cuda12_records_also_stop(tmp_path):
    distribution(tmp_path, "nvidia-cublas-cu12", "sha256=one")
    distribution(tmp_path, "nvidia-cudnn-cu12", "sha256=two")
    with pytest.raises(ValueError, match="Conflicting CUDA RECORD owners"):
        guard.check(tmp_path)


def test_cuda_without_ownership_record_stops(tmp_path):
    distribution(tmp_path, "nvidia-cublas-cu12")
    next(tmp_path.glob("lib/python*/site-packages/*/RECORD")).unlink()
    with pytest.raises(ValueError, match="Missing CUDA ownership RECORD"):
        guard.check(tmp_path)
