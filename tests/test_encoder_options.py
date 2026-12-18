"""Reproducibility options of the embedding encoders are read from the environment (no GPU, no model needed)."""
from pgk2delml.embeddings import encoders


def test_defaults_keep_the_original_behaviour(monkeypatch):
    for var in ("MONROE_CONFORMER_SEED", "ATOMJEPA_DETERMINISTIC", "ATOMJEPA_CONFORMER_SEED", "ATOMJEPA_NCONF"):
        monkeypatch.delenv(var, raising=False)
    assert encoders.options("monroe") == {"conformer_seed": None}
    assert encoders.options("atomjepa") == {"deterministic": False, "conformer_seed": 42, "n_conformers": 1}
    assert encoders.options("minimol") == {}


def test_options_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("MONROE_CONFORMER_SEED", "7")
    monkeypatch.setenv("ATOMJEPA_DETERMINISTIC", "1")
    monkeypatch.setenv("ATOMJEPA_CONFORMER_SEED", "3")
    assert encoders.options("monroe") == {"conformer_seed": 7}
    assert encoders.options("atomjepa") == {"deterministic": True, "conformer_seed": 3, "n_conformers": 1}
