"""Setup and producer artifact checks need neither network nor model imports."""
from hashlib import sha256

import pytest

from pgk2delml import artifacts
from pgk2delml.embeddings import encoders


def test_setup_downloads_exact_revision_and_verifies_bytes(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    contents = {"config.json": b'{"model": "fixture"}', "model.safetensors": b"fixture weights"}
    monkeypatch.setattr(artifacts, "ATOMJEPA_SHA256", {name: sha256(data).hexdigest() for name, data in contents.items()})
    for name, data in contents.items():
        (source / name).write_bytes(data)
    requests = []

    def download(repo, filename, *, revision):
        requests.append((repo, filename, revision))
        return source / filename.split("/")[-1]

    output = artifacts.prepare_atomjepa(tmp_path / "ready", download=download)
    assert requests == [("atom-jepa/atom-jepa", f"molecules/{name}", artifacts.ATOMJEPA_REVISION) for name in contents]
    assert artifacts.verify_atomjepa(output) == output
    (output / "model.safetensors").write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        artifacts.verify_atomjepa(output)


def test_setup_rejects_wrong_download_before_publishing(tmp_path):
    wrong = tmp_path / "wrong"
    wrong.write_bytes(b"wrong snapshot")
    with pytest.raises(ValueError, match="downloaded SHA-256 mismatch"):
        artifacts.prepare_atomjepa(tmp_path / "ready", download=lambda *a, **kw: wrong)
    assert not (tmp_path / "ready/config.json").exists()


def test_strict_factory_checks_artifacts_before_torch(tmp_path, monkeypatch):
    cfg = {"reproducibility": {"profile": "strict", "atomjepa_checkpoint": str(tmp_path)}}
    monkeypatch.setattr(encoders.repro, "torch_setup", lambda *a, **kw: pytest.fail("Torch configured before artifact validation"))
    with pytest.raises(FileNotFoundError, match="config.json"):
        encoders.atomjepa(8, cfg=cfg)
    # Options are usable by core cache consumers without checkpoint files.
    assert encoders.options("atomjepa", cfg)["checkpoint"] == str(tmp_path)
