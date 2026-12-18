"""Run the actual launchers against tiny inputs and a local scheduler stub."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from pgk2delml.config import REPO_ROOT


def test_training_preflight_matches_submission(tmp_path):
    for name in ("scripts/run.sh", "scripts/submit_all.sh", "slurm/common.sh", "configs/inputs.sha256"):
        dest = tmp_path / name
        dest.parent.mkdir(exist_ok=True)
        shutil.copy(REPO_ROOT / name, dest)
    (tmp_path / "src").symlink_to(REPO_ROOT / "src")
    marker = tmp_path / "submitted"
    stub = tmp_path / "sbatch"
    stub.write_text("#!/bin/sh\necho job >> submitted\necho 101\n")
    stub.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "PGK2_PY_CORE": sys.executable}
    cfg = {"job": "training", "mode": "exact", "stage1": {},
           "paths": {k: str(tmp_path / k) for k in ("raw", "reference", "work")}}
    (tmp_path / "custom.yaml").write_text(yaml.safe_dump(cfg))

    def run(*args, **overrides):
        return subprocess.run(["bash", "scripts/run.sh", "custom.yaml", *args], cwd=tmp_path,
                              env={**env, **overrides}, text=True, capture_output=True)

    for args in (("--dry-run",), ()):
        result = run(*args)
        assert result.returncode and "file missing" in result.stderr
        assert "would run" not in result.stdout and not marker.exists()

    pins = []
    for line in (tmp_path / "configs/inputs.sha256").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split()[1]
        path = tmp_path / Path(name).relative_to("data")
        path.parent.mkdir(exist_ok=True)
        if path.suffix != ".parquet":
            path.write_bytes(b"test")
        pins.append(f"{hashlib.sha256(b'test').hexdigest()}  {name}")
    (tmp_path / "pins").write_text("\n".join(pins))
    env["INPUT_MANIFEST"] = "pins"
    for args in (("--dry-run",), ()):
        result = run(*args, MODE="rederive")
        assert result.returncode and "PGK2_selection.parquet" in result.stderr
        assert not marker.exists()
    result = run("--dry-run")
    assert result.returncode == 0 and "input checksums: ok" in result.stdout and not marker.exists()
    result = run()
    assert result.returncode == 0, result.stderr
    assert len(marker.read_text().splitlines()) == 7
