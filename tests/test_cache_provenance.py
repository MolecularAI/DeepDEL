"""Content-bound cache regressions; no downloads or GPU."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pgk2delml import cache
from pgk2delml.config import Workspace


def test_cache_detects_order_corruption_and_truncation(tmp_path):
    path = tmp_path / "x.npy"
    X = np.arange(12, dtype=np.float32).reshape(4, 3)
    identity = {"input": cache.array_identity(X)}
    cache.save(path, X, identity, rows=4)
    cache.validate(path, identity, rows=4)
    with pytest.raises(cache.CacheMismatch, match="provenance differs"):
        cache.validate(path, {"input": cache.array_identity(X[::-1])})
    a = np.load(path)
    a[0, 0] = 99
    np.save(path, a)
    with pytest.raises(cache.CacheMismatch, match="hash differs"):
        cache.validate(path, identity)
    path.write_bytes(path.read_bytes()[:64])
    with pytest.raises(cache.CacheMismatch):
        cache.validate(path, identity)


def test_noncontiguous_array_identity_is_ordered():
    a = np.array([[1, np.nan], [3, 4]], np.float32)
    assert cache.array_identity(a[:, ::-1]) == cache.array_identity(a[:, ::-1].copy())
    assert cache.array_identity(a) != cache.array_identity(a[::-1])


def test_failed_manifest_write_never_authorizes_result(tmp_path, monkeypatch):
    from pgk2delml import features
    ws = Workspace(tmp_path, tmp_path, tmp_path)
    pd.DataFrame({"SMILES": ["C", "CC"]}).to_csv(ws.compounds, index=False)
    path = ws.features("ecfp4")
    identity = {"compounds": cache.file_hash(ws.compounds)}
    cache.save(path, np.ones((2, 3)), identity)
    atomic_json = cache.atomic_json

    def fail_manifest(path, data):
        if str(path).endswith(".manifest.json"):
            raise OSError("simulated disk failure")
        atomic_json(path, data)

    monkeypatch.setattr(cache, "atomic_json", fail_manifest)
    with pytest.raises(OSError, match="disk failure"):
        cache.save(path, np.zeros((2, 3)), identity)
    with pytest.raises(cache.CacheMismatch, match="provenance"):
        cache.validate(path, identity)
    with pytest.raises(cache.CacheMismatch, match="provenance"):
        features.load(ws, "ecfp4")


def test_fingerprint_valid_reuse_and_input_reorder(tmp_path, monkeypatch):
    from pgk2delml import features
    ws = Workspace(tmp_path, tmp_path, tmp_path)
    pd.DataFrame({"SMILES": ["C", "CC"]}).to_csv(ws.compounds, index=False)
    calls = []
    monkeypatch.setattr(features.chem, "compute_fingerprints", lambda *a, **k: calls.append(a) or np.ones((2, 3)))
    features.build_fingerprints(ws, ["ecfp4"], n_jobs=1)
    features.build_fingerprints(ws, ["ecfp4"], n_jobs=1)
    assert len(calls) == 1
    pd.DataFrame({"SMILES": ["CC", "C"]}).to_csv(ws.compounds, index=False)
    with pytest.raises(cache.CacheMismatch):
        features.build_fingerprints(ws, ["ecfp4"], n_jobs=1)
    with pytest.raises(cache.CacheMismatch, match="ordered compounds"):
        features.load(ws, "ecfp4")


@pytest.fixture
def prediction_job(tmp_path, monkeypatch):
    from pgk2delml import fitting
    ws = Workspace(tmp_path, tmp_path, tmp_path)
    pd.DataFrame({"SMILES": ["C", "CC", "CCC"]}).to_csv(ws.compounds, index=False)
    np.save(ws.features("ecfp4"), np.array([[0, 1], [2, 3], [4, 5]], np.float32))
    cfg = {"n_jobs": 1, "seed": 0, "reproducibility": {"profile": "legacy"}}
    rows, labels = np.array([0, 2]), np.array([0, 1])
    ctx = SimpleNamespace(ws=ws, cfg=cfg, n_test=2, delml_rows=lambda: (rows, labels))
    calls = []

    class Model:
        def predict(self, X):
            return X[:, 0]

    monkeypatch.setattr(fitting.models, "fit_tree", lambda *a, **k: calls.append(a) or Model())
    monkeypatch.setattr(fitting, "Context", lambda *a: ctx)
    monkeypatch.setattr(fitting, "list_jobs", lambda *a: ["g__ecfp4__rf"])
    return fitting, ctx, calls, rows, labels


def test_prediction_reuse_seed_input_and_output_validation(prediction_job, tmp_path):
    fitting, ctx, calls, rows, _ = prediction_job
    job, raw_dir = "g__ecfp4__rf", tmp_path / "raw"
    fitting.run_job(ctx, "delml", job, raw_out_dir=raw_dir)
    fitting.run_job(ctx, "delml", job, raw_out_dir=raw_dir)
    assert len(calls) == 1
    assert np.array_equal(np.load(raw_dir / f"{job}.npy"), [0, 2])
    fitting.load_predictions(ctx.ws, "delml", ctx.cfg)
    ctx.cfg["seed"] = 2
    with pytest.raises(cache.CacheMismatch):
        fitting.run_job(ctx, "delml", job)
    with pytest.raises(cache.CacheMismatch):
        fitting.load_predictions(ctx.ws, "delml", ctx.cfg)
    ctx.cfg["seed"] = 0
    rows[:] = rows[::-1]
    with pytest.raises(cache.CacheMismatch):
        fitting.run_job(ctx, "delml", job)
    rows[:] = rows[::-1]
    np.save(fitting._out(ctx.ws, "delml", job), np.zeros(2, np.float32))
    with pytest.raises(cache.CacheMismatch, match="hash differs"):
        fitting.load_predictions(ctx.ws, "delml", ctx.cfg)


def test_alternate_query_reorder_rejected_on_fit_and_load(prediction_job, tmp_path):
    fitting, ctx, _, _, _ = prediction_job
    job, directory = "g__ecfp4__rf", tmp_path / "other"
    Q = np.array([[11, 1], [22, 2]], np.float32)
    query = lambda feat: Q
    fitting.run_job(ctx, "delml", job, query=query, out_dir=directory)
    fitting.load_predictions(ctx.ws, "delml", ctx.cfg, directory=directory, query=query)
    Q[:] = Q[::-1]
    with pytest.raises(cache.CacheMismatch):
        fitting.run_job(ctx, "delml", job, query=query, out_dir=directory)
    with pytest.raises(cache.CacheMismatch):
        fitting.load_predictions(ctx.ws, "delml", ctx.cfg, directory=directory, query=query)


def test_embedding_chunks_bind_weights_options_and_inputs(tmp_path, monkeypatch):
    from pgk2delml.embeddings import __main__ as embeddings
    pd.DataFrame({"SMILES": ["C", "CC", "CCC"], "is_library": [True] * 3}).to_csv(tmp_path / "compounds.csv", index=False)
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"weights-v1")
    calls, opts = [], {"seed": 1}

    def factory(batch, *, cfg=None):
        def encode(smiles):
            calls.append(smiles)
            return np.ones((len(smiles), 2), np.float32)
        encode.cache_artifacts = [checkpoint]
        return encode

    monkeypatch.setitem(embeddings.encoders.ENCODERS, "minimol", factory)
    monkeypatch.setattr(embeddings.encoders, "options", lambda *a: opts.copy())
    monkeypatch.setattr(embeddings, "CHUNK", 2)
    args = ["minimol", "--work", str(tmp_path)]
    embeddings.main(args)
    embeddings.main(args)
    assert len(calls) == 2
    checkpoint.write_bytes(b"weights-v2")
    with pytest.raises(cache.CacheMismatch):
        embeddings.main(args)
    checkpoint.write_bytes(b"weights-v1")
    opts["seed"] = 2
    with pytest.raises(cache.CacheMismatch):
        embeddings.main(args)
    opts["seed"] = 1
    (tmp_path / "features/minimol.npy").unlink()
    pd.DataFrame({"SMILES": ["CCC", "CC", "C"], "is_library": [True] * 3}).to_csv(tmp_path / "compounds.csv", index=False)
    with pytest.raises(cache.CacheMismatch, match="chunk input"):
        embeddings.main(args)


def test_strict_feature_consumer_requires_verified_strict_embeddings(tmp_path, monkeypatch):
    from pgk2delml import features
    from pgk2delml.embeddings import encoders
    ws = Workspace(tmp_path, tmp_path, tmp_path)
    pd.DataFrame({"SMILES": ["C", "CC"]}).to_csv(ws.compounds, index=False)
    path = ws.features("sand")
    np.save(path, np.ones((2, 3), np.float32))
    cfg = {"reproducibility": {"profile": "strict"}}
    with pytest.raises(cache.CacheMismatch, match="provenance"):
        features.load(ws, "sand", cfg=cfg)
    identity = {"kind": "embedding", "compounds": cache.file_hash(ws.compounds),
                "runtime": {"profile": {"profile": "legacy"}}, "options": {}}
    cache.save(path, np.ones((2, 3), np.float32), identity)
    with pytest.raises(cache.CacheMismatch, match="strict embedding producer"):
        features.load(ws, "sand", cfg=cfg)
    identity["runtime"]["profile"]["profile"] = "strict"
    monkeypatch.setattr(encoders, "options", lambda *a: {})
    cache.save(path, np.ones((2, 3), np.float32), identity)
    assert features.load(ws, "sand", cfg=cfg).shape == (2, 3)


def test_prediction_consumer_accepts_different_producer_packages(prediction_job, monkeypatch):
    fitting, ctx, calls, _, _ = prediction_job
    job = "g__ecfp4__rf"
    fitting.run_job(ctx, "delml", job)
    monkeypatch.setattr(cache, "software", lambda *a: {"numpy": "different-consumer-version"})
    fitting.load_predictions(ctx.ws, "delml", ctx.cfg)
    with pytest.raises(cache.CacheMismatch, match="provenance differs"):
        fitting.run_job(ctx, "delml", job)
    assert len(calls) == 1


def test_alternate_query_raw_binding_changes_even_with_equal_matrix(prediction_job, tmp_path):
    fitting, ctx, _, _, _ = prediction_job
    binding = {"raw_compounds": "first"}

    def query(feat):
        return np.ones((2, 2), np.float32)

    query.cache_identity = lambda feat: binding.copy()
    job, directory = "g__ecfp4__rf", tmp_path / "alternate"
    fitting.run_job(ctx, "delml", job, query=query, out_dir=directory)
    binding["raw_compounds"] = "changed"
    with pytest.raises(cache.CacheMismatch):
        fitting.run_job(ctx, "delml", job, query=query, out_dir=directory)
    with pytest.raises(cache.CacheMismatch):
        fitting.load_predictions(ctx.ws, "delml", ctx.cfg, directory=directory, query=query)


def test_model_identity_detects_editable_source_and_loaded_weights(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    code = source / "conformers.py"
    code.write_text("SEED = 1\n")
    weights = np.ones((2, 2), np.float32)

    class Model:
        def state_dict(self):
            return {"weights": weights}

    def encode(smiles):
        pass

    encode.cache_model = Model()
    encode.cache_source_roots = [source]
    original = cache.model_identity(encode)
    code.write_text("SEED = 2\n")
    assert cache.model_identity(encode) != original
    code.write_text("SEED = 1\n")
    weights += 1
    assert cache.model_identity(encode) != original


def test_kumo_resolver_hashes_actual_local_checkpoint(tmp_path, monkeypatch):
    import importlib.util
    import sys
    root = tmp_path / "sdm"
    loader = root / "models/kumo/tabular/model.py"
    loader.parent.mkdir(parents=True)
    loader.write_text('''class KumoTabular:
    def __init__(self, size="large"):
        pass
    def _load_from_pretrained(self, size):
        filename = f"{size}/classifier.pt"
        return download_checkpoint(repo_id="nvidia/Kumo-Tabular", filename=filename, revision="v1.0.0")
''')
    checkpoint = tmp_path / "classifier.pt"
    checkpoint.write_bytes(b"actual-weights")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(try_to_load_from_cache=lambda **kw: str(checkpoint)))
    original = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace(submodule_search_locations=[str(root)]) if name == "sdm" else original(name))
    first = cache.kumo_artifact_identity()
    checkpoint.write_bytes(b"changed-weights")
    assert cache.kumo_artifact_identity() != first
    loader.write_text(loader.read_text().replace('"v1.0.0"', '"v2.0.0"'))
    with pytest.raises(RuntimeError, match="recipe differs"):
        cache.kumo_artifact_identity()


def test_embedding_failure_and_imputation_masks_survive_reuse(tmp_path, monkeypatch):
    from pgk2delml.embeddings import __main__ as embeddings
    pd.DataFrame({"SMILES": ["bad-lib", "good", "bad-train"], "is_library": [True, True, False]}).to_csv(tmp_path / "compounds.csv", index=False)
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"fixed")
    calls = []

    def factory(batch, *, cfg=None):
        def encode(smiles):
            calls.append(smiles)
            encode.failures = {s: "conformer_embedding_failed" for s in smiles if s.startswith("bad")}
            return np.array([[np.nan] if s.startswith("bad") else [2] for s in smiles], np.float32)
        encode.cache_artifacts = [weights]
        return encode

    monkeypatch.setitem(embeddings.encoders.ENCODERS, "atomjepa", factory)
    args = ["atomjepa", "--work", str(tmp_path)]
    embeddings.main(args)
    path = tmp_path / "features/atomjepa.npy"
    metadata = cache.read_manifest(path)["metadata"]
    assert metadata == {"failed_rows": [0, 2], "imputed_rows": [0], "nan_rows": [2],
                        "failures": {"0": "conformer_embedding_failed", "2": "conformer_embedding_failed"}}
    assert np.load(path)[0, 0] == 2
    embeddings.main(args)
    assert len(calls) == 1
    assert cache.read_manifest(path)["metadata"] == metadata


def test_tree_model_persistence_cross_catalogue_reuse_and_runtime_metadata(tmp_path, monkeypatch):
    from pgk2delml import fitting, models
    ws = Workspace(tmp_path, tmp_path, tmp_path)
    rng = np.random.default_rng(0)
    X_all = rng.standard_normal((24, 6)).astype(np.float32)
    pd.DataFrame({"SMILES": [f"C{'C' * i}" for i in range(24)]}).to_csv(ws.compounds, index=False)
    cache.save(ws.features("ecfp4"), X_all, {"compounds": cache.file_hash(ws.compounds)}, rows=24)
    cfg = {"n_jobs": 2, "seed": 0, "reproducibility": {"profile": "strict"}}
    rows = np.arange(16)
    labels = np.array([0, 1] * 8, dtype=int)
    ctx = SimpleNamespace(ws=ws, cfg=cfg, n_test=16, delml_rows=lambda: (rows, labels))
    fit_calls = []
    real_fit_tree = models.fit_tree

    def spy_fit(*args, **kwargs):
        fit_calls.append(args[0])
        return real_fit_tree(*args, **kwargs)

    monkeypatch.setattr(fitting.models, "fit_tree", spy_fit)
    job = "g__ecfp4__rf"
    raw1 = tmp_path / "raw1"
    fitting.run_job(ctx, "delml", job, raw_out_dir=raw1)
    assert fit_calls == ["rf"]

    model_path = fitting._model_out(ws, "delml", job)
    assert model_path.exists()
    model_meta = cache.read_manifest(model_path)["metadata"]
    pred_meta = cache.read_manifest(fitting._out(ws, "delml", job))["metadata"]
    assert "runtime_env" in model_meta and "runtime_env" in pred_meta
    assert model_meta["runtime_env"]["profile"] == "strict"
    assert "OMP_NUM_THREADS" in model_meta["runtime_env"]["environment"]

    # Score a brand-new query catalogue: must reuse the persisted model without refitting
    Q2 = X_all[16:]
    out2, raw2 = tmp_path / "preds2", tmp_path / "raw2"
    fitting.run_job(ctx, "delml", job, query=lambda _: Q2, out_dir=out2, raw_out_dir=raw2)
    assert fit_calls == ["rf"]
    reused_raw = np.load(raw2 / f"{job}.npy")
    reused_pct = np.load(out2 / f"{job}.npy")

    # Force a fresh refit and confirm bit-for-bit parity with the persisted model
    out3, raw3 = tmp_path / "preds3", tmp_path / "raw3"
    fitting.run_job(ctx, "delml", job, force=True, query=lambda _: Q2, out_dir=out3, raw_out_dir=raw3)
    assert fit_calls == ["rf", "rf"]
    assert np.array_equal(reused_raw, np.load(raw3 / f"{job}.npy"))
    assert np.array_equal(reused_pct, np.load(out3 / f"{job}.npy"))

    # Tampering with the persisted model or changing the seed must fail closed
    model_path.write_bytes(b"corrupted")
    with pytest.raises(cache.CacheMismatch, match="hash differs"):
        fitting.run_job(ctx, "delml", job, query=lambda _: Q2, out_dir=tmp_path / "preds4")


def test_npz_diagnostics_cache_roundtrip_and_tamper_detection(tmp_path):
    path = tmp_path / "diag.npz"
    identity = {"kind": "kumo_diagnostics", "job": "rdkit_physchem"}
    arrays = {"run0_probabilities": np.array([0.1, 0.9], np.float32), "run0_columns": np.array([0, 2], np.int64)}
    cache.save_npz(path, arrays, identity, metadata={"runs": [{"run": 0, "seed": 1, "flipped": False}]})
    data = cache.validate_npz(path, identity)
    assert data["metadata"]["runs"][0]["seed"] == 1
    with pytest.raises(cache.CacheMismatch, match="provenance differs"):
        cache.validate_npz(path, {"kind": "kumo_diagnostics", "job": "monroe"})
    path.write_bytes(path.read_bytes()[:-4] + b"xxxx")
    with pytest.raises(cache.CacheMismatch, match="hash differs"):
        cache.validate_npz(path, identity)
