"""Strict Atom-JEPA chemistry outcomes without checkpoints, model loads or GPUs."""
import multiprocessing
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pgk2delml.embeddings import encoders

SMI = "C[C@H](O)C"


def test_logged_zero_of_one_conformer_failure():
    failed = "CNC(=O)C[C@H]1CN(Cc2ccc(N3CCCC3)nc2)C[C@@H](CCCNC(=O)OCc2ccccc2)N1CC(=O)NCC1(c2ccc(Cl)cc2)CC1"
    exception = RuntimeError(f"{failed!r}: embedded 0 of 1 conformers")
    assert encoders._atomjepa_chemistry_failure(exception, failed, 1) == "insufficient_conformers"


def install_samples(monkeypatch, function):
    monkeypatch.setitem(sys.modules, "atom_jepa", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "atom_jepa.conformers", SimpleNamespace(smiles_to_samples=function))


@pytest.mark.parametrize("exception,code", [
    (ValueError(f"invalid SMILES: {SMI!r}"), "invalid_smiles"),
    (ValueError(f"{SMI!r}: MMFF94 has no parameters for some atoms"), "forcefield_parameters_unavailable"),
    (RuntimeError(f"{SMI!r}: embedded 0 of 4 conformers"), "insufficient_conformers"),
    (RuntimeError(f"{SMI!r}: embedded 3 of 4 conformers"), "insufficient_conformers"),
])
def test_known_chemistry_failures_return_picklable_outcome_without_retry(monkeypatch, exception, code):
    calls = []

    def fail(smi, *, num_conformers, seed):
        calls.append((smi, num_conformers, seed))
        raise exception

    install_samples(monkeypatch, fail)
    result = encoders._conformers_atomjepa(4, seed=17, strict=True)(SMI)
    assert result.conformers == []
    assert result.failure_code == code
    assert pickle.loads(pickle.dumps(result)) == result
    assert calls == [(SMI, 4, 17)]


@pytest.mark.parametrize("exception", [
    ValueError("invalid SMILES: 'CCN'"),
    ValueError(f"{SMI!r}: MMFF94 has no parameters for some atoms (unexpected suffix)"),
    RuntimeError(f"{SMI!r}: embedded 0 of 1 conformers"),
    RuntimeError("'CCN': embedded 0 of 4 conformers"),
    RuntimeError(f"{SMI!r}: embedded 4 of 4 conformers"),
    RuntimeError(f"{SMI!r}: embedded -1 of 4 conformers"),
    RuntimeError(f"{SMI!r}: embedded 00 of 4 conformers"),
    RuntimeError(f"{SMI!r}: embedded 0 of 4 conformers\n"),
    ValueError(f"{SMI!r}: embedded 0 of 4 conformers"),
    RuntimeError("CUDA out of memory"),
    RuntimeError("operation does not have a deterministic implementation"),
    ValueError("unexpected input/backend error"),
])
def test_near_miss_and_operational_errors_propagate_with_cause(monkeypatch, exception):
    def fail(*args, **kwargs):
        raise exception

    install_samples(monkeypatch, fail)
    with pytest.raises(RuntimeError, match="strict Atom-JEPA conformer") as error:
        encoders._conformers_atomjepa(4, strict=True)(SMI)
    assert error.value.__cause__ is exception


def test_legacy_retries_one_conformer_and_retains_none_on_error(monkeypatch):
    calls = []

    def fail(*args, **kwargs):
        calls.append(kwargs['num_conformers'])
        raise RuntimeError('legacy chemistry or execution error')

    install_samples(monkeypatch, fail)
    assert encoders._conformers_atomjepa(4)(SMI) is None
    assert calls == [4, 1]


def test_parallel_outcomes_keep_source_order_and_failure_codes(monkeypatch):
    if 'fork' not in multiprocessing.get_all_start_methods():
        pytest.skip('fake upstream module is inherited using fork')

    def samples(smi, *, num_conformers, seed):
        if smi == 'bad':
            raise RuntimeError(f"{smi!r}: embedded 0 of {num_conformers} conformers")
        value = int(smi[-1])
        return [{"atomic_numbers": SimpleNamespace(numpy=lambda: np.array([6])),
                 "node_coordinates": SimpleNamespace(numpy=lambda: np.full((1, 3), value, np.float32))}
                for _ in range(num_conformers)]

    install_samples(monkeypatch, samples)
    helper = encoders._conformers_atomjepa(2, strict=True)
    with multiprocessing.get_context('fork').Pool(2) as pool:
        outcomes = pool.map(helper, ['good3', 'bad', 'good1', 'bad'], chunksize=1)
    assert [outcome.failure_code for outcome in outcomes] == [None, 'insufficient_conformers', None, 'insufficient_conformers']
    assert outcomes[0].conformers[0][1][0, 0] == 3
    assert outcomes[2].conformers[0][1][0, 0] == 1
    assert [len(outcome.conformers) for outcome in outcomes] == [2, 0, 2, 0]


def test_encoder_maps_outcomes_to_nan_rows_and_resets_failure_metadata(monkeypatch):
    def samples(smi, *, num_conformers, seed):
        assert num_conformers == 2 and seed == 42
        if smi.startswith('bad'):
            raise ValueError(f"invalid SMILES: {smi!r}")
        value = int(smi[-1])
        return [{"atomic_numbers": SimpleNamespace(numpy=lambda: np.array([6])),
                 "node_coordinates": SimpleNamespace(numpy=lambda i=i: np.full((1, 3), value + i, np.float32))}
                for i in range(num_conformers)]

    class Tensor:
        def __init__(self, array):
            self.array = array

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.array

    class Model:
        def embed(self, flat, **kwargs):
            return Tensor(np.array([np.full(768, coordinates[0, 0], np.float32) for _, coordinates in flat]))

    install_samples(monkeypatch, samples)
    sys.modules['atom_jepa'].AtomJEPA = SimpleNamespace(from_pretrained=lambda *a, **kw: Model())
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    monkeypatch.setattr(encoders.repro, 'torch_setup', lambda *a, **kw: None)
    monkeypatch.setattr(encoders, 'verify_atomjepa', lambda *a: None)
    monkeypatch.setattr(encoders, '_device', lambda cfg: 'cpu')
    monkeypatch.setattr(multiprocessing, 'Pool', lambda *a: SimpleNamespace(map=lambda fn, smiles, **kw: list(map(fn, smiles))))
    cfg = {'reproducibility': {'profile': 'strict', 'device': 'cpu', 'atomjepa_n_conformers': 2}}
    encode = encoders.atomjepa(64, cfg=cfg)
    smiles = ['good3', 'bad-lib', 'good1', 'bad-train']
    first = encode(smiles)
    assert first.shape == (4, 768) and first.dtype == np.float32
    assert np.array_equal(np.isnan(first).all(1), [False, True, False, True])
    assert np.all(first[0] == 3.5) and np.all(first[2] == 1.5)
    assert encode.failures == {'bad-lib': 'invalid_smiles', 'bad-train': 'invalid_smiles'}
    second = encode(smiles)
    assert np.array_equal(first, second, equal_nan=True)
    encode(['good1'])
    assert encode.failures == {}
