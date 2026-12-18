"""Fresh-process encoder repeatability; exact native-array comparison by default."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pgk2delml import cache, reproducibility
from pgk2delml.config import load_config
from pgk2delml.embeddings import encoders


def compare(a, b, *, atol=0, rtol=0):
    """Keep shape/dtype/nonfinite masks and require a nonempty finite comparison."""
    a, b = np.asarray(a), np.asarray(b)
    result = {"shape_a": list(a.shape), "shape_b": list(b.shape), "dtype_a": a.dtype.str,
              "dtype_b": b.dtype.str, "atol": atol, "rtol": rtol, "equal": False}
    if a.shape != b.shape or a.dtype != b.dtype or not a.size:
        result["reason"] = "shape/dtype mismatch or empty comparison"
        return result
    same_masks = all(np.array_equal(fn(a), fn(b)) for fn in (np.isnan, np.isposinf, np.isneginf))
    finite = np.isfinite(a) & np.isfinite(b)
    n = int(finite.sum())
    result.update(masks_equal=same_masks, finite_values=n,
                  native_bytes_equal=cache.array_identity(a) == cache.array_identity(b))
    if not n:
        result["reason"] = "no finite values to compare"
        return result
    delta = np.abs(a[finite].astype(np.float64) - b[finite].astype(np.float64))
    result.update(max_abs_difference=float(delta.max()), different_finite_values=int(np.count_nonzero(delta)))
    equal_values = np.allclose(a[finite], b[finite], atol=atol, rtol=rtol) if (atol or rtol) and a.dtype.kind == "f" else result["native_bytes_equal"]
    result["equal"] = bool(same_masks and equal_values)
    return result


def worker(args):
    import pgk2delml
    cfg = load_config(args.config)
    reproducibility.configure(cfg)
    smiles = pd.read_csv(Path(args.work) / "compounds.csv").SMILES.tolist()[:args.n]
    if not smiles:
        raise ValueError("No input compounds")
    order = np.arange(len(smiles))[::-1] if args.reverse else np.arange(len(smiles))
    encode = encoders.ENCODERS[args.model](args.batch_size, cfg=cfg)
    start = time.time()
    raw = np.asarray(encode([smiles[i] for i in order]))
    if raw.ndim != 2 or len(raw) != len(smiles):
        raise ValueError(f"Invalid encoder output shape: {raw.shape}")
    raw = raw[np.argsort(order)]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "raw.npy", raw, allow_pickle=False)
    for name, fn in (("nan", np.isnan), ("positive_infinity", np.isposinf), ("negative_infinity", np.isneginf)):
        np.save(output / f"{name}_mask.npy", fn(raw), allow_pickle=False)
    failures = getattr(encode, "failures", {})
    from check_reproducibility import execution_report, parameter_placement
    cache.atomic_json(output / "provenance.json", {"smiles": smiles, "failures": [failures.get(s) for s in smiles],
        "options": encoders.options(args.model, cfg), "runtime": cache.runtime_identity(cfg),
        "weights": cache.model_identity(encode), "module_path": pgk2delml.__file__,
        "source": cache.source_identity(__file__, encoders.__file__, reproducibility.__file__),
        "seconds": time.time() - start, "reversed": args.reverse, "pid": os.getpid(),
        "execution": execution_report(cfg), "actual_model_parameters": parameter_placement(getattr(encode, "cache_model", None))})
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=sorted(encoders.ENCODERS))
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--work", default="work")
    ap.add_argument("--config")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--output", help="new directory for arrays and comparison report")
    ap.add_argument("--tol", "--atol", dest="atol", type=float, default=0)
    ap.add_argument("--rtol", type=float, default=0)
    ap.add_argument("--reverse-diagnostic", action="store_true")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--reverse", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.n < 1 or args.batch_size < 1 or args.atol < 0 or args.rtol < 0:
        ap.error("counts must be positive and tolerances nonnegative")
    if args.worker:
        return worker(args)
    output = Path(args.output or Path(args.work) / f"determinism_{args.model}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    for name in ["A", "B"] + (["reversed"] if args.reverse_diagnostic else []):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--model", args.model,
               "--n", str(args.n), "--work", str(Path(args.work).resolve()), "--batch-size", str(args.batch_size),
               "--output", str(output / name)]
        if args.config:
            cmd += ["--config", str(Path(args.config).resolve())]
        if name == "reversed":
            cmd += ["--reverse"]
        subprocess.run(cmd, env=env, check=True)
    a, b = (np.load(output / name / "raw.npy", allow_pickle=False) for name in ("A", "B"))
    result = compare(a, b, atol=args.atol, rtol=args.rtol)
    pa, pb = (json.loads((output / name / "provenance.json").read_text()) for name in ("A", "B"))
    result.update(ordered_inputs_equal=pa["smiles"] == pb["smiles"], failure_codes_equal=pa["failures"] == pb["failures"],
                  separate_process_ids=pa["pid"] != pb["pid"] and os.getpid() not in {pa["pid"], pb["pid"]},
                  producer_contract_equal=all(pa[k] == pb[k] for k in ("options", "runtime", "weights", "source", "module_path", "actual_model_parameters")))
    result["equal"] &= all(result[k] for k in ("ordered_inputs_equal", "failure_codes_equal", "separate_process_ids", "producer_contract_equal"))
    report = {"contract": "tolerance" if args.atol or args.rtol else "exact native bytes", "fresh_processes": True, "repeat": result}
    if args.reverse_diagnostic:
        report["reversed_order_diagnostic"] = compare(a, np.load(output / "reversed/raw.npy"), atol=args.atol, rtol=args.rtol)
    cache.atomic_json(output / "comparison.json", report)
    print(json.dumps(report, indent=2))
    return 0 if result["equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
