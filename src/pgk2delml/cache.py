"""Content-bound, fail-closed NumPy caches with readable JSON provenance.

Hashes are computed from bytes, never inferred from timestamps. A manifest is
published last, so an interrupted write cannot authorize reuse of a partial file.
"""
from __future__ import annotations

import hashlib
import contextvars
import functools
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import tempfile

import numpy as np

SCHEMA = 1
BLOCK = 8 * 1024 * 1024
_HASH_SCOPE = contextvars.ContextVar("cache_content_hashes", default=None)


def read_operation(fn):
    """Hash each immutable input file once per operation, never across calls.

    This scope is a read snapshot, not a timestamp-based persistent hash cache.
    Pipeline writers must not mutate inputs concurrently with a computation.
    """
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if _HASH_SCOPE.get() is not None:
            return fn(*args, **kwargs)
        token = _HASH_SCOPE.set({})
        try:
            return fn(*args, **kwargs)
        finally:
            _HASH_SCOPE.reset(token)
    return wrapped


def _invalidate(path):
    memo = _HASH_SCOPE.get()
    if memo is not None:
        memo.pop(str(Path(path).resolve()), None)


class CacheMismatch(RuntimeError):
    """An existing result cannot be verified for the requested computation."""


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def file_hash(path: str | Path) -> str:
    key = str(Path(path).resolve())
    memo = _HASH_SCOPE.get()
    if memo is not None and key in memo:
        return memo[key]
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(BLOCK), b""):
            h.update(block)
    value = h.hexdigest()
    if memo is not None:
        memo[key] = value
    return value


def array_identity(array: np.ndarray) -> dict:
    """Hash C-order contents in bounded blocks (also supports noncontiguous views)."""
    a = np.asarray(array)
    if a.dtype.hasobject:
        raise TypeError("Cache identities require numeric arrays")
    h = hashlib.sha256()
    it = np.nditer(a, flags=["external_loop", "buffered", "zerosize_ok"],
                   op_flags=["readonly"], order="C", buffersize=max(1, BLOCK // a.dtype.itemsize))
    for block in it:
        h.update(block.tobytes())
    return {"shape": list(a.shape), "dtype": a.dtype.str, "sha256": h.hexdigest()}


def missing_rows(array: np.ndarray) -> np.ndarray:
    """Find NaN feature rows without a whole-matrix temporary mask."""
    a = np.asarray(array)
    if a.ndim != 2:
        raise ValueError(f"Expected a feature matrix, got {a.shape}")
    out = np.empty(len(a), dtype=bool)
    step = max(1, BLOCK // max(1, a.shape[1] * a.dtype.itemsize))
    for start in range(0, len(a), step):
        out[start:start + step] = np.isnan(a[start:start + step]).any(1)
    return out


def software(*packages: str) -> dict:
    out = {}
    for package in packages:
        try:
            out[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            out[package] = None
    return out


def source_identity(*paths: str | Path) -> dict:
    return {Path(p).name: file_hash(p) for p in paths}


def manifest_path(path: str | Path) -> Path:
    return Path(str(path) + ".manifest.json")


def _fail(path: Path, reason: str):
    raise CacheMismatch(f"Cannot reuse {path}: {reason}. Use a fresh workspace/output directory or rerun with force/--force; legacy arrays may be imported as inputs, but are not verified computation caches.")


def read_manifest(path: str | Path) -> dict:
    path = Path(path)
    try:
        data = json.loads(manifest_path(path).read_text())
        if data["schema"] != SCHEMA or not isinstance(data["identity"], dict):
            raise ValueError("unsupported schema")
        return data
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _fail(path, f"missing or invalid provenance ({exc})")


def validate(path: str | Path, identity: dict | None = None, *, rows: int | None = None) -> dict:
    """Verify identity, file contents and NumPy structure before reuse."""
    path = Path(path)
    data = read_manifest(path)
    if identity is not None and data["identity"] != identity:
        _fail(path, "computation/input provenance differs")
    try:
        output = data["output"]
        if file_hash(path) != output["sha256"]:
            _fail(path, "output content hash differs")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(a.shape) != output["shape"] or a.dtype.str != output["dtype"]:
            _fail(path, "output shape or dtype differs")
        if rows is not None and (a.ndim == 0 or a.shape[0] != rows):
            _fail(path, "output row count differs")
    except CacheMismatch:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _fail(path, f"invalid output ({exc})")
    return data


def atomic_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp, path)
        _invalidate(path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def save(path: str | Path, array: np.ndarray, identity: dict, *, rows: int | None = None, metadata: dict | None = None) -> None:
    """Publish an array and then its provenance; remove old authorization first."""
    path, a = Path(path), np.asarray(array)
    if rows is not None and (a.ndim == 0 or a.shape[0] != rows):
        raise ValueError(f"Expected {rows} rows for {path}, got {a.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.save(fh, a, allow_pickle=False)
            fh.flush()
            os.fsync(fh.fileno())
        output = {"shape": list(a.shape), "dtype": a.dtype.str, "sha256": file_hash(temp)}
        atomic_json(Path(str(path) + ".cache-required.json"), {"schema": SCHEMA})
        manifest_path(path).unlink(missing_ok=True)
        os.replace(temp, path)
        _invalidate(path)
        atomic_json(manifest_path(path), {"schema": SCHEMA, "identity": identity, "output": output, "metadata": metadata or {}})
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def save_model(path: str | Path, model, identity: dict, *, metadata: dict | None = None) -> None:
    """Atomically persist a fitted model and its content-bound provenance."""
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            joblib.dump(model, fh)
            fh.flush()
            os.fsync(fh.fileno())
        output = {"format": "joblib", "bytes": os.path.getsize(temp), "sha256": file_hash(temp)}
        atomic_json(Path(str(path) + ".cache-required.json"), {"schema": SCHEMA})
        manifest_path(path).unlink(missing_ok=True)
        os.replace(temp, path)
        _invalidate(path)
        atomic_json(manifest_path(path), {"schema": SCHEMA, "identity": identity, "output": output, "metadata": metadata or {}})
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def load_model(path: str | Path, identity: dict | None = None):
    """Verify content-bound provenance and load a persisted fitted model."""
    import joblib

    path = Path(path)
    data = read_manifest(path)
    if identity is not None and data["identity"] != identity:
        _fail(path, "computation/input provenance differs")
    try:
        output = data["output"]
        if file_hash(path) != output["sha256"]:
            _fail(path, "output content hash differs")
        return joblib.load(path)
    except CacheMismatch:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _fail(path, f"invalid model artifact ({exc})")


def save_npz(path: str | Path, arrays: dict[str, np.ndarray], identity: dict, *, metadata: dict | None = None) -> None:
    """Atomically persist a named archive of NumPy arrays and its provenance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **{k: np.asarray(v) for k, v in arrays.items()})
            fh.flush()
            os.fsync(fh.fileno())
        output = {"format": "npz", "keys": sorted(arrays), "bytes": os.path.getsize(temp), "sha256": file_hash(temp)}
        atomic_json(Path(str(path) + ".cache-required.json"), {"schema": SCHEMA})
        manifest_path(path).unlink(missing_ok=True)
        os.replace(temp, path)
        _invalidate(path)
        atomic_json(manifest_path(path), {"schema": SCHEMA, "identity": identity, "output": output, "metadata": metadata or {}})
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def validate_npz(path: str | Path, identity: dict | None = None) -> dict:
    """Verify identity and file hash of a persisted .npz archive."""
    path = Path(path)
    data = read_manifest(path)
    if identity is not None and data["identity"] != identity:
        _fail(path, "computation/input provenance differs")
    try:
        output = data["output"]
        if file_hash(path) != output["sha256"]:
            _fail(path, "output content hash differs")
        with np.load(path, allow_pickle=False) as archive:
            if sorted(archive.files) != output["keys"]:
                _fail(path, "output archive keys differ")
    except CacheMismatch:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _fail(path, f"invalid npz artifact ({exc})")
    return data


def tree_runtime_identity(cfg=None) -> dict:
    """CPU/thread runtime metadata recorded in tree manifests (non-invalidating provenance)."""
    from . import reproducibility

    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "SLURM_CPUS_PER_TASK", "PYTHONHASHSEED")
    return {
        "profile": reproducibility.resolve(cfg)["profile"],
        "environment": {n: os.environ.get(n) for n in names},
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }


def source_tree_identity(root: str | Path) -> dict:
    """Hash source/config contents, including editable code outside version metadata."""
    root = Path(root)
    if root.is_file():
        return {"sha256": file_hash(root), "files": 1}
    files = {}
    for path in sorted(root.rglob("*")):
        if any(p in {".git", ".venv", "__pycache__"} for p in path.relative_to(root).parts):
            continue
        if path.is_file() and path.suffix in {".py", ".pyi", ".yaml", ".yml", ".json", ".so"}:
            files[str(path.relative_to(root))] = file_hash(path)
    return {"sha256": digest(files), "files": len(files)}


def model_identity(encode) -> dict:
    """Hash loaded checkpoint contents, including package-managed/downloaded weights."""
    import inspect

    artifacts = {}
    for item in getattr(encode, "cache_artifacts", []):
        path = Path(item)
        files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        for f in files:
            if not f.is_file():
                raise ValueError(f"Model artifact missing: {f}")
            artifacts[str(f)] = file_hash(f)
    model = getattr(encode, "cache_model", None)
    states = {}
    visited = set()

    def visit(obj, prefix="model"):
        if obj is None or id(obj) in visited:
            return
        visited.add(id(obj))
        if callable(getattr(obj, "state_dict", None)):
            for key, tensor in sorted(obj.state_dict().items()):
                if hasattr(tensor, "detach"):
                    tensor = tensor.detach().cpu().contiguous()
                    # Byte views also support bfloat16, which NumPy cannot represent.
                    import torch
                    states[prefix + "." + key] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                        "bytes": array_identity(tensor.reshape(-1).view(torch.uint8).numpy())}
                else:
                    states[prefix + "." + key] = array_identity(np.asarray(tensor))
            return
        for attr in ("model", "encoder", "module", "network", "net"):
            visit(getattr(obj, attr, None), prefix + "." + attr)

    visit(model)
    if not states and not artifacts:
        raise ValueError("Encoder exposes no verifiable model weights; attach cache_model or cache_artifacts before caching")
    source = {}
    roots = list(getattr(encode, "cache_source_roots", []))
    if model is not None:
        import importlib.util
        try:
            spec = importlib.util.find_spec(type(model).__module__.split(".")[0])
            if spec and spec.submodule_search_locations and type(model).__module__.split(".")[0] not in {"torch", "numpy"}:
                roots.extend(spec.submodule_search_locations)
        except (ImportError, ValueError):
            pass
    for root in roots:
        source[str(root)] = source_tree_identity(root)
    if model is not None:
        try:
            path = inspect.getfile(type(model))
            source.update(source_identity(path))
        except (TypeError, OSError):
            pass
    return {"artifacts": artifacts, "state": digest(states) if states else None, "source": source}


def runtime_identity(cfg=None) -> dict:
    """Producer execution settings that can affect numerical results."""
    from . import reproducibility

    names = ("CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "OPENBLAS_NUM_THREADS", "SLURM_CPUS_PER_TASK", "NVIDIA_TF32_OVERRIDE")
    out = {"profile": reproducibility.resolve(cfg), "environment": {n: os.environ.get(n) for n in names},
           "software": software("numpy", "rdkit", "torch", "minimol", "atom-jepa", "chemprop")}
    try:
        import torch
        out["torch"] = {"cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
            "memory_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math_sdp": torch.backends.cuda.math_sdp_enabled(),
            "selected_device": reproducibility.device(cfg)}
        if out["torch"]["selected_device"] == "cuda":
            out["torch"]["device"] = torch.cuda.get_device_name()
    except ImportError:
        out["torch"] = None
    return out


def kumo_runtime_identity(cfg=None) -> dict:
    """Producer-only inputs used by SDM's internal memory/batch planner.

    Call after torch_setup. Consumers use the stored producer identity and must
    not inspect CUDA or recompute these hardware-dependent settings.
    """
    out = runtime_identity(cfg)
    out["sdm"] = {"chunk_memory_fraction": float(os.environ.get("SDM_CHUNK_MEMORY_FRACTION", "0.05"))}
    if (out.get("torch") or {}).get("selected_device") == "cuda":
        import torch
        device = torch.cuda.current_device()
        out["torch"]["device_total_memory_bytes"] = int(torch.cuda.get_device_properties(device).total_memory)
        fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        out["torch"]["per_process_memory_fraction"] = float(fraction(device)) if callable(fraction) else None
    return out


def kumo_artifact_identity() -> dict:
    """Hash the checkpoint requested by the installed SDM loader, without downloads."""
    import ast
    import importlib.util
    from huggingface_hub import try_to_load_from_cache

    spec = importlib.util.find_spec("sdm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("SDM is not installed in this producer environment")
    root = Path(next(iter(spec.submodule_search_locations)))
    loader = root / "models" / "kumo" / "tabular" / "model.py"
    requests = []
    try:
        tree = ast.parse(loader.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "download_checkpoint":
                values = {kw.arg: kw.value for kw in node.keywords}
                args = {k: ast.literal_eval(values[k]) for k in ("repo_id", "revision")}
                filename = values["filename"]
                if isinstance(filename, ast.Name) and filename.id == "filename":
                    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KumoTabular")
                    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
                    defaults = dict(zip([a.arg for a in init.args.args][-len(init.args.defaults):], init.args.defaults))
                    if ast.literal_eval(defaults["size"]) != "large":
                        raise ValueError("default model size differs")
                    expected = ast.dump(ast.parse('f"{size}/classifier.pt"', mode="eval").body)
                    if not any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "filename" for t in n.targets)
                               and ast.dump(n.value) == expected for n in ast.walk(tree)):
                        raise ValueError("classification checkpoint filename differs")
                    args["filename"] = "large/classifier.pt"
                else:
                    args["filename"] = ast.literal_eval(filename)
                requests.append(args)
    except (OSError, SyntaxError, ValueError, KeyError, StopIteration) as exc:
        raise RuntimeError("Cannot verify this SDM loader; run the repository Kumo environment setup") from exc
    request = {"repo_id": "nvidia/Kumo-Tabular", "filename": "large/classifier.pt", "revision": "v1.0.0"}
    if requests != [request]:
        raise RuntimeError("Installed SDM checkpoint recipe differs; run the repository Kumo environment setup")
    checkpoint = try_to_load_from_cache(**request)
    if not isinstance(checkpoint, str) or not Path(checkpoint).is_file():
        raise RuntimeError("Pinned Kumo checkpoint is absent from the Hugging Face cache; run the repository Kumo environment setup before fitting")
    return {"request": request, "sha256": file_hash(checkpoint), "source": source_tree_identity(root)}
