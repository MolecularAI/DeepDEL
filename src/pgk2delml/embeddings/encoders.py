"""One encoder factory per model. Each factory loads the model and returns ``encode(list[str]) -> (n, d) array``.

Locations of external code / checkpoints are read from environment variables:

=========  =======================================  ====================================================
model      source                                   environment variables
=========  =======================================  ====================================================
monroe     github.com/blazejba/Monroe               MONROE_HOME (repo), MONROE_CKPT (default $MONROE_HOME/checkpoint)
minimol    pip install minimol                      (weights are downloaded by the package)
sand       github.com/pfizer-opensource/SAND        SAND_HOME (repo), SAND_CKPT (default checkpoints/sand_k256_m32.ckpt)
chemeleon  github.com/JacksonBurns/chemeleon        CHEMELEON_CKPT (default ~/.chemprop/chemeleon_mp.pt; downloaded from Zenodo)
atomjepa   github.com/khelverskovp/atom-jepa        (pretrained "molecules" checkpoint via ``AtomJEPA.from_pretrained``)
=========  =======================================  ====================================================

The shipped pipeline YAML selects the strict profile. Factories called without
configuration preserve the legacy environment options below. Strict profile
settings take precedence over these variables and require a fresh process.

``MONROE_CONFORMER_SEED=<int>``
    Monroe builds its RDKit conformers with ``randomSeed=-1``: the result for a molecule then depends on the molecules its worker process
    handled before it, hence on the number of CPUs and the chunking. With a seed every molecule gets the same, independent conformer, and two
    runs give the same embeddings. The values differ from those of the default behaviour (cosine about 0.98).
``ATOMJEPA_DETERMINISTIC=1``
    Atom-JEPA runs in bf16 on the GPU, which is not repeatable (two calls differ by up to 0.3). With this option the model runs in fp32 with
    deterministic algorithms (slower; unsupported operations fail). The conformers are always seeded
    (``ATOMJEPA_CONFORMER_SEED``, default 42 = the package default).
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import reproducibility as repro
from ..artifacts import ATOMJEPA_DEFAULT, verify_atomjepa


def _atomjepa_checkpoint(cfg: dict | None = None) -> str:
    configured = repro.resolve(cfg)["atomjepa_checkpoint"] or os.environ.get("ATOMJEPA_CHECKPOINT")
    if configured:
        return str(Path(configured).expanduser().resolve())
    return str(ATOMJEPA_DEFAULT) if repro.strict_enabled(cfg) else "molecules"


def _device(cfg: dict | None = None) -> str:
    return repro.device(cfg)


def options(model: str, cfg: dict | None = None) -> dict:
    """Reproducibility options in effect for ``model`` (written next to the embeddings as ``<model>.json``)."""
    if repro.strict_enabled(cfg):
        runtime = repro.resolve(cfg)
        common = {"profile": "strict", "global_seed": runtime["seeds"]["global"],
                  "precision": "fp32", "attention": "math", "deterministic": True,
                  "device": runtime["device"]}
        if model == "monroe":
            return {**common, "conformer_seed": runtime["seeds"]["monroe_conformer"],
                    "graph_policy": "seeded_3d_no_timeout_no_fallback"}
        if model == "atomjepa":
            return {**common, "conformer_seed": runtime["seeds"]["atomjepa_conformer"],
                    "n_conformers": runtime["atomjepa_n_conformers"], "cuequivariance": False,
                    "checkpoint": _atomjepa_checkpoint(cfg)}
        return common
    if model == "monroe":
        seed = os.environ.get("MONROE_CONFORMER_SEED")
        return {"conformer_seed": int(seed) if seed not in (None, "") else None}
    if model == "atomjepa":
        return {"deterministic": os.environ.get("ATOMJEPA_DETERMINISTIC", "0") == "1",
                "conformer_seed": int(os.environ.get("ATOMJEPA_CONFORMER_SEED", 42)), "n_conformers": int(os.environ.get("ATOMJEPA_NCONF", 1))}
    return {}


def _seed_monroe_conformers(seed: int) -> None:
    """Give every Monroe conformer the same RDKit seed (``rdDistGeom`` is replaced by a proxy inside Monroe's featurizer only)."""
    from monroe.model import featurizer

    real = featurizer.rdDistGeom

    class _Seeded:
        def ETKDGv3(self):
            params = real.ETKDGv3()
            params.randomSeed = seed
            return params

        def __getattr__(self, name):
            return getattr(real, name)

    featurizer.rdDistGeom = _Seeded()


class _ChemistryFailure(ValueError):
    """A classified, deterministic molecular input failure."""


def _strict_monroe_graphs(smiles, failures=None):
    """Build seeded 3D graphs without upstream alarms or silent 2D fallback."""
    from monroe.model import featurizer
    from rdkit import Chem

    built = []
    for smi in smiles:
        try:
            source = Chem.MolFromSmiles(smi)
            if source is None:
                raise _ChemistryFailure("invalid_smiles")
            mol = Chem.MolFromInchi(Chem.MolToInchi(source), sanitize=False)
            if mol is None:
                raise _ChemistryFailure("inchi_roundtrip_failed")
            Chem.SanitizeMol(mol)
            mol = Chem.AddHs(mol, addCoords=False)
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
            try:
                conf = featurizer.predict_structure(mol)
            except ValueError as exc:
                code = {"Failed to predict structure with ETKDGv3.": "conformer_embedding_failed",
                        "MMFF and UFF parameters not available.": "forcefield_parameters_unavailable"}.get(str(exc))
                if code is None:
                    raise
                raise _ChemistryFailure(code) from exc
            graph = featurizer.build_from_mol_and_coords(
                mol=mol, pos_rdkit=np.asarray(conf.GetPositions(), dtype=np.float32),
                stereo_augmentation=True, symmetrize=True)
            if source.GetNumBonds() and graph["edge_index"].shape[1] == 0:
                raise _ChemistryFailure("inchi_bonds_lost")
        except (_ChemistryFailure, Chem.rdchem.MolSanitizeException) as exc:
            if failures is not None:
                failures[smi] = str(exc) if isinstance(exc, _ChemistryFailure) else "sanitization_failed"
            continue
        except Exception as exc:
            raise RuntimeError(f"strict Monroe 3D graph failed for {smi!r}; no 2D fallback allowed") from exc
        built.append((smi, graph))
    return built


def monroe(batch_size: int, *, cfg: dict | None = None):
    """Monroe: 720-d frozen GritTransformer embedding (molecules that fail featurisation give NaN rows)."""
    repro.torch_setup(cfg)
    home = Path(os.environ["MONROE_HOME"])
    sys.path.insert(0, str(home))
    from monroe.eval.embed import embed_smiles
    from monroe.eval import embed as embed_module
    from monroe.model.ckpt import load_ckpt

    opts = options("monroe", cfg)
    if opts["conformer_seed"] is not None:
        _seed_monroe_conformers(opts["conformer_seed"])
    dev = _device(cfg)
    encoder = load_ckpt(os.environ.get("MONROE_CKPT", str(home / "checkpoint"))).to(dev).eval()

    def encode(smiles):
        encode.failures = {}
        if repro.strict_enabled(cfg):
            original = embed_module.featurize_smiles
            try:
                embed_module.featurize_smiles = lambda items, n_workers=None: _strict_monroe_graphs(items, encode.failures)
                emb = embed_smiles(smiles, encoder, device=dev, batch_size=batch_size)
            finally:
                embed_module.featurize_smiles = original
        else:
            emb = embed_smiles(smiles, encoder, device=dev, batch_size=batch_size)
        out = np.full((len(smiles), 720), np.nan, dtype=np.float32)
        for i, s in enumerate(smiles):
            if s in emb:
                out[i] = emb[s]
        return out

    encode.cache_model = encoder
    encode.failures = {}
    encode.cache_source_roots = [str(home / "monroe")]
    encode.cache_artifacts = [os.environ.get("MONROE_CKPT", str(home / "checkpoint"))]
    return encode


def minimol(batch_size: int, *, cfg: dict | None = None):
    """MiniMol: 512-d frozen embedding."""
    repro.torch_setup(cfg)
    import torch
    from minimol import Minimol

    if repro.resolve(cfg)["device"] != "auto" and _device(cfg) != ("cuda" if torch.cuda.is_available() else "cpu"):
        raise RuntimeError("MiniMol selects its own device; run with CUDA_VISIBLE_DEVICES='' for an explicit CPU run")
    model = Minimol(batch_size=batch_size)

    def encode(smiles):
        out = np.full((len(smiles), 512), np.nan, dtype=np.float32)
        for i in range(0, len(smiles), batch_size):
            batch = smiles[i : i + batch_size]
            try:
                out[i : i + len(batch)] = torch.stack(model(batch)).cpu().numpy()
            except Exception as exc:                       # legacy retries change batch shape
                if repro.strict_enabled(cfg):
                    raise RuntimeError("strict MiniMol batch failed; fallback batching is disabled") from exc
                for j, s in enumerate(batch):
                    try:
                        out[i + j] = model([s])[0].cpu().numpy()
                    except Exception:
                        pass
        return out

    import pkg_resources
    encode.cache_model = model.predictor.predictor
    encode.cache_artifacts = [pkg_resources.resource_filename("minimol.ckpts.minimol_v1", name)
                              for name in ("state_dict.pth", "config.yaml", "base_shape.yaml")]
    return encode


def sand(batch_size: int, *, cfg: dict | None = None):
    """SAND (shape-aware neural descriptor): 512-d embedding from the 2D graph."""
    repro.torch_setup(cfg)
    import torch

    home = Path(os.environ["SAND_HOME"])
    sys.path.insert(0, str(home))
    from sand import Model

    ckpt = os.environ.get("SAND_CKPT", str(home / "checkpoints" / "sand_k256_m32.ckpt"))
    model_cfg = str(home / "sand" / "config" / "compression.yml")
    model = Model.load_from_checkpoint(ckpt, model_cfg, map_location=_device(cfg)).eval()

    def encode(smiles):
        out = []
        for i in range(0, len(smiles), batch_size):
            batch = smiles[i : i + batch_size]
            try:
                with torch.no_grad():
                    out.append(model.encode_smiles(batch, batch_size=len(batch)).cpu().numpy())
            except Exception as exc:
                if repro.strict_enabled(cfg):
                    raise RuntimeError("strict SAND batch failed; fallback batching is disabled") from exc
                rows = []
                for s in batch:
                    try:
                        with torch.no_grad():
                            rows.append(model.encode_smiles([s], batch_size=1).cpu().numpy()[0])
                    except Exception:
                        rows.append(np.full(512, np.nan, dtype=np.float32))
                out.append(np.stack(rows))
        return np.vstack(out)

    encode.cache_model = model
    encode.cache_artifacts = [ckpt]
    encode.cache_source_roots = [str(home / "sand")]
    return encode


def chemeleon(batch_size: int, *, cfg: dict | None = None):
    """CheMeleon: 2048-d frozen foundation-model fingerprint (needs ``chemprop>=2.2``)."""
    repro.torch_setup(cfg)
    from urllib.request import urlretrieve

    import torch
    from chemprop import featurizers, nn
    from chemprop.data import BatchMolGraph
    from chemprop.models import MPNN
    from chemprop.nn import RegressionFFN
    from rdkit.Chem import MolFromSmiles

    path = Path(os.environ.get("CHEMELEON_CKPT", Path.home() / ".chemprop" / "chemeleon_mp.pt"))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve("https://zenodo.org/records/15460715/files/chemeleon_mp.pt", path)
    ckpt = torch.load(path, weights_only=True)
    mp = nn.BondMessagePassing(**ckpt["hyper_parameters"])
    mp.load_state_dict(ckpt["state_dict"])
    model = MPNN(message_passing=mp, agg=nn.MeanAggregation(), predictor=RegressionFFN(input_dim=mp.output_dim)).eval().to(_device(cfg))
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()

    def encode(smiles):
        out = []
        for i in range(0, len(smiles), batch_size):
            bmg = BatchMolGraph([featurizer(MolFromSmiles(s)) for s in smiles[i : i + batch_size]])
            bmg.to(device=model.device)
            with torch.no_grad():
                out.append(model.fingerprint(bmg).numpy(force=True))
        return np.vstack(out)

    encode.cache_model = model
    encode.cache_artifacts = [str(path)]
    return encode


def atomjepa(batch_size: int, *, cfg: dict | None = None):
    """Atom-JEPA ("molecules" checkpoint): 768-d rotation-invariant embedding, mean over ETKDG+MMFF conformers.

    Molecules whose conformer generation fails give NaN rows.
    """
    opts = options("atomjepa", cfg)
    checkpoint = _atomjepa_checkpoint(cfg)
    if repro.strict_enabled(cfg):
        verify_atomjepa(checkpoint)
    repro.torch_setup(cfg, deterministic=opts["deterministic"])
    from multiprocessing import Pool

    import torch
    from atom_jepa import AtomJEPA

    n_conf, seed = opts["n_conformers"], opts["conformer_seed"]
    dev = _device(cfg)
    precision = "fp32" if (dev == "cpu" or opts["deterministic"]) else "auto"
    model = AtomJEPA.from_pretrained(checkpoint, device=dev, precision=precision,
                                   **({"cuequivariance": False, "compile": False} if repro.strict_enabled(cfg) else {}))
    pool = Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))

    def encode(smiles):
        strict = repro.strict_enabled(cfg)
        confs = pool.map(_conformers_atomjepa(n_conf, seed, strict=strict), smiles, chunksize=8)
        encode.failures = {}
        flat, owner = [], []
        for i, result in enumerate(confs):
            cs = result.conformers if strict else result
            if strict and result.failure_code is not None:
                encode.failures[smiles[i]] = result.failure_code
            if cs:
                flat += cs
                owner += [i] * len(cs)
        out = np.full((len(smiles), 768), np.nan, dtype=np.float32)
        if flat:
            emb = model.embed(flat, degrees="all", invariant=True, batch_size=batch_size).float().cpu().numpy().reshape(len(flat), -1)
            owner = np.array(owner)
            for i in range(len(smiles)):
                idx = np.where(owner == i)[0]
                if len(idx):
                    out[i] = emb[idx].mean(0)
        return out

    encode.cache_model = model
    encode.failures = {}
    encode.cache_artifacts = [checkpoint] if checkpoint != "molecules" else []
    return encode


@dataclass(frozen=True)
class _AtomJEPAConformers:
    """Picklable strict worker result, including classified chemistry failures."""

    conformers: list
    failure_code: str | None = None


def _atomjepa_chemistry_failure(exc: Exception, smi: str, requested: int) -> str | None:
    """Recognize only the installed conformer builder's explicit input failures."""
    message = str(exc)
    if isinstance(exc, ValueError):
        if message == f"invalid SMILES: {smi!r}":
            return "invalid_smiles"
        if message == f"{smi!r}: MMFF94 has no parameters for some atoms":
            return "forcefield_parameters_unavailable"
    if isinstance(exc, RuntimeError):
        match = re.fullmatch(re.escape(repr(smi)) + r": embedded ([0-9]+) of " + str(requested) + r" conformers", message)
        if match:
            obtained = int(match[1])
            if 0 <= obtained < requested and message == f"{smi!r}: embedded {obtained} of {requested} conformers":
                return "insufficient_conformers"
    return None


class _conformers_atomjepa:
    """Picklable SMILES worker: strict structured outcome; legacy conformer list or None."""

    def __init__(self, n_conf: int, seed: int = 42, *, strict: bool = False):
        self.n_conf, self.seed = n_conf, seed
        self.strict = strict

    def __call__(self, smi: str):
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
        from atom_jepa.conformers import smiles_to_samples

        if self.strict:
            try:
                conformers = [(s["atomic_numbers"].numpy(), s["node_coordinates"].numpy())
                              for s in smiles_to_samples(smi, num_conformers=self.n_conf, seed=self.seed)]
                return _AtomJEPAConformers(conformers)
            except Exception as exc:
                code = _atomjepa_chemistry_failure(exc, smi, self.n_conf)
                if code is not None:
                    return _AtomJEPAConformers([], code)
                raise RuntimeError(f"strict Atom-JEPA conformer construction failed for {smi!r}") from exc

        for n in (self.n_conf, 1):
            try:
                return [(s["atomic_numbers"].numpy(), s["node_coordinates"].numpy()) for s in smiles_to_samples(smi, num_conformers=n, seed=self.seed)]
            except Exception:
                continue
        return None


ENCODERS = {"monroe": monroe, "minimol": minimol, "sand": sand, "chemeleon": chemeleon, "atomjepa": atomjepa}
