"""Setup checks verify bytes and locate bundled files without model imports."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "scripts/verify_model_artifacts.py"
spec = importlib.util.spec_from_file_location("verify_model_artifacts", MODULE)
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


def fixture_manifest(tmp_path, *, distribution=False):
    folder = tmp_path / "weights"
    folder.mkdir()
    content = b"fixed checkpoint fixture"
    (folder / "weights.pt").write_bytes(content)
    entry = {"directory": "weights", "files": {"weights.pt": sha256(content).hexdigest()}}
    if distribution:
        entry["distribution"] = "minimol"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"minimol": entry}))
    return folder, manifest


def test_valid_setup_artifact(tmp_path):
    folder, manifest = fixture_manifest(tmp_path)
    assert verifier.verify("minimol", root=tmp_path, manifest=manifest) == folder


@pytest.mark.parametrize("content", [None, b"wrong checkpoint"])
def test_missing_or_changed_setup_artifact(tmp_path, content):
    folder, manifest = fixture_manifest(tmp_path)
    path = folder / "weights.pt"
    if content is None:
        path.unlink()
    else:
        path.write_bytes(content)
    with pytest.raises((FileNotFoundError, ValueError), match=str(path)):
        verifier.verify("minimol", root=tmp_path, manifest=manifest)


def test_bundled_artifact_uses_distribution_metadata(tmp_path, monkeypatch):
    folder, manifest = fixture_manifest(tmp_path, distribution=True)
    requested = []

    class Bundled:
        def locate_file(self, path):
            requested.append(path)
            return tmp_path / path

    monkeypatch.setattr(verifier, "distribution", lambda name: Bundled())
    assert verifier.verify("minimol", manifest=manifest) == folder
    assert requested == ["weights"]


def test_atomjepa_setup_and_producer_hashes_agree():
    from pgk2delml.artifacts import ATOMJEPA_SHA256

    manifest = json.loads((MODULE.parents[1] / "configs/model_artifacts.json").read_text())
    assert manifest["atomjepa"]["files"] == ATOMJEPA_SHA256
