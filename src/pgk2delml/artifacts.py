"""Immutable checkpoint contract shared by setup and model producers."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import shutil

ATOMJEPA_REVISION = "bf14d025fc864d689dbad1ac9c55b8b7054af11e"
ATOMJEPA_SHA256 = {
    "config.json": "554fdf12fd72d88ce32e11d463324c1e0a923cdc0ffcd439863041933424782e",
    "model.safetensors": "0406152686fbae9f737f2c70c9acaf2da0eba6ad57e530142adfee47df75882f",
}
ATOMJEPA_DEFAULT = Path(__file__).resolve().parents[2] / "external/weights/atomjepa/molecules"


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_atomjepa(path: str | Path) -> Path:
    """Require the reviewed config and weights; never import a model or use CUDA."""
    folder = Path(path).expanduser().resolve()
    for name, expected in ATOMJEPA_SHA256.items():
        artifact = folder / name
        if not artifact.is_file():
            raise FileNotFoundError(f"Atom-JEPA artifact missing: {artifact}; run scripts/setup_envs.sh atomjepa")
        actual = _sha256(artifact)
        if actual != expected:
            raise ValueError(f"Atom-JEPA SHA-256 mismatch for {artifact}: expected {expected}, got {actual}")
    return folder


def prepare_atomjepa(output: str | Path, *, download=None) -> Path:
    """Fetch the immutable snapshot, verify its bytes, and publish local artifacts."""
    if download is None:
        from huggingface_hub import hf_hub_download

        download = hf_hub_download
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name in ATOMJEPA_SHA256:
        source = Path(download("atom-jepa/atom-jepa", f"molecules/{name}", revision=ATOMJEPA_REVISION))
        actual = _sha256(source)
        if actual != ATOMJEPA_SHA256[name]:
            raise ValueError(f"Atom-JEPA downloaded SHA-256 mismatch for {source}: got {actual}")
        temporary = output / f".{name}.part"
        shutil.copyfile(source, temporary)
        temporary.replace(output / name)
    return verify_atomjepa(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["atomjepa"])
    parser.add_argument("--output", type=Path, default=ATOMJEPA_DEFAULT)
    args = parser.parse_args()
    print(prepare_atomjepa(args.output))


if __name__ == "__main__":
    main()
