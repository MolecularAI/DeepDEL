"""CPU checks of strict configuration and numerical/failure contracts."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pgk2delml import models, reproducibility as repro
from pgk2delml.embeddings import encoders

STRICT = {"reproducibility": {"profile": "strict"}}


def test_strict_options_use_yaml_not_legacy_environment(monkeypatch):
    monkeypatch.setenv("MONROE_CONFORMER_SEED", "123")
    monkeypatch.setenv("ATOMJEPA_DETERMINISTIC", "0")
    monkeypatch.setenv("ATOMJEPA_NCONF", "9")
    assert encoders.options("monroe", STRICT)["conformer_seed"] == 42
    atom = encoders.options("atomjepa", STRICT)
    assert (atom["deterministic"], atom["conformer_seed"], atom["n_conformers"], atom["cuequivariance"]) == (True, 42, 1, False)
    cfg = {"seed": 5, "reproducibility": {"profile": "strict", "seeds": {"kumo_run_start": 7}}}
    seeds = repro.seed_plan(cfg)
    assert seeds["tree"] == 5
    assert (seeds["kumo_context"], seeds["kumo_orientation"], seeds["kumo_run_start"]) == (0, 0, 7)


@pytest.mark.parametrize("raw", [{"profile": "typo"}, {"seeds": {"bad": 1}}, {"seeds": {"tree": True}},
                                 {"atomjepa_n_conformers": 0}, {"device": "unknown"}, {"deterministic": True}])
def test_invalid_options_fail(raw):
    with pytest.raises(ValueError):
        repro.resolve({"reproducibility": raw})


def test_strict_rejects_incompatible_cublas(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        repro.configure(STRICT)


@pytest.mark.parametrize("name", ["rf", "et"])
def test_forests_fit_parallel_predict_in_fixed_order(name):
    rng = np.random.default_rng(9)
    X = rng.normal(size=(80, 7))
    y = np.arange(80) % 2
    first = models.fit_tree(name, X, y, n_jobs=2, reproducibility=STRICT)
    second = models.fit_tree(name, X, y, n_jobs=1, reproducibility=STRICT)
    assert first.estimator.n_estimators == 500
    assert first.estimator.n_jobs == 2
    assert np.array_equal(first.predict(X), second.predict(X))
    assert first.estimator.n_jobs == 2
    assert models.make_tree(name).serial_prediction is False


def test_serial_prediction_restores_parallelism_on_error():
    class Estimator:
        n_jobs = 8

        def predict_proba(self, X):
            assert self.n_jobs == 1
            raise RuntimeError("prediction failed")

    model = models.TreeModel(Estimator(), serial_prediction=True)
    with pytest.raises(RuntimeError, match="prediction failed"):
        model.predict(np.zeros((1, 2)))
    assert model.estimator.n_jobs == 8


def test_lgbm_strict_parameters_preserve_recipe():
    pytest.importorskip("lightgbm")
    legacy = models.make_tree("lgbm").estimator.get_params()
    strict = models.make_tree("lgbm", reproducibility=STRICT).estimator.get_params()
    assert strict.pop("deterministic") is True
    assert strict.pop("force_col_wise") is True
    assert strict == legacy


def test_atomjepa_strict_conformer_error_is_not_nan(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("unsupported conformer operation")

    monkeypatch.setitem(sys.modules, "atom_jepa", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "atom_jepa.conformers", SimpleNamespace(smiles_to_samples=fail))
    with pytest.raises(RuntimeError, match="strict Atom-JEPA conformer") as err:
        encoders._conformers_atomjepa(1, strict=True)("CCO")
    assert "unsupported conformer" in str(err.value.__cause__)
    assert encoders._conformers_atomjepa(1)("CCO") is None


def test_strict_monroe_distinguishes_chemistry_and_operational_failures(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("MMFF and UFF parameters not available.")

    featurizer = SimpleNamespace(predict_structure=fail)
    monkeypatch.setitem(sys.modules, "monroe", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "monroe.model", SimpleNamespace(featurizer=featurizer))
    failures = {}
    assert encoders._strict_monroe_graphs(["CCO", "not a smiles"], failures) == []
    assert failures == {"CCO": "forcefield_parameters_unavailable", "not a smiles": "invalid_smiles"}

    def operational(*args, **kwargs):
        raise RuntimeError("out of memory")

    featurizer.predict_structure = operational
    with pytest.raises(RuntimeError, match="no 2D fallback") as err:
        encoders._strict_monroe_graphs(["CCO"], {})
    assert str(err.value.__cause__) == "out of memory"
