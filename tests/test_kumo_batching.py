"""Kumo query batches concatenate raw probabilities before global rank averaging."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pgk2delml import cache, models
from pgk2delml.config import REPO_ROOT, load_config

STRICT = {"reproducibility": {"profile": "strict"}}


def test_profile_defaults_yaml_null_and_explicit_override():
    assert models.KumoTabular().chunk == 20000
    assert models.KumoTabular(chunk=np.int64(17)).chunk == 17
    assert models.KumoTabular(reproducibility=STRICT).chunk == 512
    assert models.KumoTabular(chunk=20000, reproducibility=STRICT).chunk == 20000
    strict = {**STRICT, "delml": {"kumo_query_chunk": None}}
    assert models.kumo_query_chunk(strict) == 512
    strict["delml"]["kumo_query_chunk"] = 128
    assert models.KumoTabular(reproducibility=strict).chunk == 128
    assert models.KumoTabular(chunk=17, reproducibility=strict).chunk == 17
    assert models.kumo_query_chunk(load_config()) == 512
    assert models.kumo_query_chunk(load_config(REPO_ROOT / "configs/legacy_features.yaml")) == 20000


@pytest.mark.parametrize("value", [0, -1, True, False, 512.0, "512"])
def test_invalid_query_chunk_fails_before_loading_model(value):
    with pytest.raises(ValueError, match="positive integer"):
        models.KumoTabular(chunk=value)
    with pytest.raises(ValueError, match="positive integer"):
        models.kumo_query_chunk({**STRICT, "delml": {"kumo_query_chunk": value}})


@pytest.mark.parametrize("n_query,explicit_chunk,effective", [(1027, None, 512), (1024, None, 512), (5, 2, 2)])
def test_raw_chunks_concatenate_before_ranking_and_report_exact_plan(monkeypatch, n_query, explicit_chunk, effective):
    instances, diagnostics = [], []

    class Table:
        def __init__(self, X, y=None):
            self.X, self.y = np.asarray(X), y
        def drop_columns(self, name):
            return self
        def __getitem__(self, key):
            return self.y

    class Generator:
        def __init__(self, **kwargs):
            pass
        def manual_seed(self, value):
            self.seed = value
            return self

    class Predictor:
        def __init__(self, **kwargs):
            self.calls, self.cleared = [], False
            instances.append(self)
        def fit(self, **kwargs):
            assert kwargs["num_estimators"] == 8
            self.seed = kwargs["generator"].seed
        def predict(self, table):
            self.calls.append(table.X.copy())
            p = table.X[:, 0] / 5000 + self.seed / 10000
            if self.seed % 2 == 0:
                p = 1 - p
            return SimpleNamespace(to_pandas=lambda: pd.DataFrame({0: 1 - p, 1: p}))
        def clear(self):
            self.cleared = True

    monkeypatch.setitem(sys.modules, "sdm", SimpleNamespace(models=SimpleNamespace(KumoTabular=Predictor)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Generator=Generator, Tensor=type("StubTensor", (), {}), float32="float32", float16="float16",
        amp=SimpleNamespace(autocast=lambda *a, **k: nullcontext())))
    monkeypatch.setattr(models.repro, "torch_setup", lambda *a, **k: None)
    monkeypatch.setattr(models.repro, "device", lambda *a: "cpu")
    monkeypatch.setattr(models.KumoTabular, "_table", lambda self, X, y=None: Table(X, y))
    context = np.r_[np.arange(1000, 1032), np.arange(256)].reshape(-1, 1).astype(np.float64)
    labels = np.r_[np.ones(32, int), np.zeros(256, int)]
    values = np.random.default_rng(42).permutation(n_query)
    query = values.reshape(-1, 1).astype(np.float64)
    model = models.KumoTabular(chunk=explicit_chunk, reproducibility=STRICT, diagnostics=diagnostics.append).fit(context, labels)
    result = model.predict(query)
    expected = values.argsort().argsort() / (n_query - 1.)
    assert np.array_equal(result, expected)
    boundaries = np.asarray([(i, min(i + effective, n_query)) for i in range(0, n_query, effective)])
    for index, (instance, detail) in enumerate(zip(instances, diagnostics), start=1):
        assert instance.cleared
        assert [len(a) for a in instance.calls[1:]] == [stop - start for start, stop in boundaries]
        assert np.array_equal(np.concatenate(instance.calls[1:]), query)
        raw = values / 5000 + index / 10000
        if index % 2 == 0:
            raw = 1 - raw
        assert np.array_equal(detail["probabilities"], raw)
        assert detail["flipped"] == (index % 2 == 0)
        assert detail["query_chunk"] == effective
        assert np.array_equal(detail["query_boundaries"], boundaries)
        assert len(detail["orientation_rows"]) == 232


def test_kumo_memory_provenance_records_sdm_and_actual_cuda_limits(monkeypatch):
    def runtime(cfg):
        return {"torch": {"selected_device": "cuda"}}
    monkeypatch.setattr(cache, "runtime_identity", runtime)
    cuda = SimpleNamespace(current_device=lambda: 3,
        get_device_properties=lambda device: SimpleNamespace(total_memory=24 * 1024**3),
        get_per_process_memory_fraction=lambda device: 0.75)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.delenv("SDM_CHUNK_MEMORY_FRACTION", raising=False)
    first = cache.kumo_runtime_identity(STRICT)
    assert first["sdm"]["chunk_memory_fraction"] == 0.05
    assert first["torch"]["device_total_memory_bytes"] == 24 * 1024**3
    assert first["torch"]["per_process_memory_fraction"] == 0.75
    monkeypatch.setenv("SDM_CHUNK_MEMORY_FRACTION", "0.1")
    assert cache.kumo_runtime_identity(STRICT) != first


def test_kumo_cpu_memory_report_does_not_access_cuda(monkeypatch):
    monkeypatch.setattr(cache, "runtime_identity", lambda cfg: {"torch": {"selected_device": "cpu"}})
    class NoCuda:
        def __getattr__(self, name):
            raise AssertionError("CPU report must not access CUDA")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=NoCuda()))
    assert cache.kumo_runtime_identity(STRICT)["torch"] == {"selected_device": "cpu"}


def test_effective_chunk_is_bound_and_consumer_never_inspects_cuda(tmp_path, monkeypatch):
    from pgk2delml import fitting
    from pgk2delml.config import Workspace
    ws = Workspace(tmp_path, tmp_path, tmp_path)
    ws.compounds.write_text("SMILES\nC\nCC\n")
    matrix = np.array([[1.], [2.]], np.float32)
    np.save(ws.features("ecfp4"), matrix)
    cfg = {**STRICT, "delml": {"kumo_query_chunk": None}}
    ctx = SimpleNamespace(ws=ws, cfg=cfg, n_test=2)
    labels = np.array([0, 1])
    producer = {"runtime": {"sdm": {"chunk_memory_fraction": 0.05}, "torch": {"device_total_memory_bytes": 123}}}
    identity = fitting._identity(ctx, "kumo", "ecfp4", matrix, labels,
        fitting._query_identity(None, "ecfp4", matrix), producer=producer)
    assert identity["prediction_options"]["kumo_query_chunk"] == 512
    path = fitting._out(ws, "kumo", "ecfp4")
    cache.save(path, np.array([0., 1.], np.float32), identity)
    monkeypatch.setattr(fitting, "Context", lambda *a: ctx)
    monkeypatch.setattr(fitting, "list_jobs", lambda *a: ["ecfp4"])
    monkeypatch.setattr(fitting, "_prepare_job", lambda *a: ("ecfp4", matrix, labels))
    monkeypatch.setattr(fitting.features, "load", lambda *a, **k: matrix)
    monkeypatch.setattr(cache, "kumo_runtime_identity", lambda *a: (_ for _ in ()).throw(AssertionError("Consumer inspected CUDA")))
    assert np.array_equal(fitting.load_predictions(ws, "kumo", cfg)["ecfp4"], [0., 1.])
    cfg["delml"]["kumo_query_chunk"] = 256
    with pytest.raises(cache.CacheMismatch, match="provenance differs"):
        fitting.load_predictions(ws, "kumo", cfg)
