"""Staged, fresh-process subset acceptance harness (a fixture, not a benchmark).

prepare -> fingerprints/encoders -> kumo-isolation -> trees -> kumo -> select -> compare.
All model recipes and estimator counts come from production code. Output directories
A and B are independent; --reuse-only proves reuse in a third fresh process.
"""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pgk2delml import cache, compounds, features, fitting, io, models, reproducibility, selection, steps, trainsets
from pgk2delml.config import Workspace, load_config
from check_determinism import compare

ENCODERS = ["monroe", "minimol", "sand", "chemeleon", "atomjepa"]


def _json(path, value):
    cache.atomic_json(path, value)


def _eligible(table, negatives, positives):
    from rdkit import Chem
    rows, counts, seen = [], {0: 0, 1: 0}, set()
    for index, row in table.iterrows():
        label = int(row.label)
        if counts[label] >= (positives if label else negatives) or row.SMILES in seen:
            continue
        mol = Chem.MolFromSmiles(row.SMILES)
        if mol is None or not 3 <= mol.GetNumHeavyAtoms() <= 80:
            continue
        rows.append(index)
        counts[label] += 1
        seen.add(row.SMILES)
        if counts == {0: negatives, 1: positives}:
            break
    if counts != {0: negatives, 1: positives}:
        raise ValueError(f"Insufficient eligible curated rows: {counts}")
    return table.loc[rows].copy(), rows


def prepare(args):
    root, source = Path(args.root).resolve(), Path(args.source_root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    src = Workspace(source / "data/raw", source / "data/reference", root / "unused")
    tables, selected = {}, {}
    for name in ("delml", "ndal"):
        full = pd.read_csv(src.reference / f"training_set_{name}.csv")
        if name == "ndal":
            full = full[full.source != trainsets.DEL_POSITIVE]
        tables[name], selected[name] = _eligible(full, args.negatives, args.positives)
    al = io.read_active_learning(src)
    chosen_al = pd.concat([al[al.Label == label].head(4) for label in (1, 0)], ignore_index=True)
    if len(chosen_al) != 8:
        raise ValueError("Need four actual AL positives and four actual AL negatives")
    test = io.read_library(src, "test")
    al_ids = set(chosen_al.CatalogID)
    ordinary = test[~test.CatalogID.isin(al_ids)].drop_duplicates("SMILES").head(args.n_query - 8)
    al_test = test.set_index("CatalogID").loc[chosen_al.CatalogID].reset_index()
    query = pd.concat([ordinary, al_test], ignore_index=True)
    if len(query) != args.n_query or query.SMILES.duplicated().any():
        raise ValueError("Fixture query SMILES must be unique")
    with zipfile.ZipFile(src.raw / io.LIBRARY_ZIP) as zf:
        validation = pd.read_csv(zf.open(io.LIBRARY_MEMBERS["validation"]), encoding="latin-1", nrows=64)
    validation = validation[["CatalogID", "SMILES"]].drop_duplicates("SMILES").head(8)
    refs = pd.read_csv(src.reference / "external_references.csv")
    docking = pd.read_csv(src.reference / "docking_cnn_vs.csv")
    docking = docking[docking.CatalogID.isin(query.CatalogID)]
    if len(docking) != len(query):
        raise ValueError("Frozen docking fixture must cover every query ID")
    base = load_config()
    base.pop("_path", None)
    base["n_jobs"], base["library"]["n_test"] = args.n_jobs, len(query)
    base["reproducibility"]["profile"] = "strict"
    base["reproducibility"]["device"] = args.device
    if args.atomjepa_checkpoint:
        base["reproducibility"]["atomjepa_checkpoint"] = str(Path(args.atomjepa_checkpoint).resolve())
    base["stage1"].update(ndal_top=32, ext_top=8, docking_top=8, al_similarity_top=8)
    base["selection"].update(n_total=8, n_delml_slots=5, delml_cluster_pool=32,
                               similarity_slot_candidates=len(query) - len(chosen_al))
    for run in ("A", "B"):
        runroot = root / run
        raw, reference, work = (runroot / part for part in ("raw", "reference", "work"))
        for directory in (raw, reference, work / "tables"):
            directory.mkdir(parents=True)
        with zipfile.ZipFile(raw / io.LIBRARY_ZIP, "w") as zf:
            for scope, data in (("test", query), ("validation", validation)):
                info = zipfile.ZipInfo(io.LIBRARY_MEMBERS[scope], date_time=(2020, 1, 1, 0, 0, 0))
                zf.writestr(info, data.to_csv(index=False))
        chosen_al.to_csv(raw / io.AL_FILE, index=False)
        query[["CatalogID"]].to_csv(raw / io.SUBMISSION_EXAMPLE, index=False)
        pd.DataFrame(columns=["CatalogID", "SMILES"]).to_csv(reference / "al_smiles_corrections.csv", index=False)
        # Presumed-inactive decoys use unlabelled query molecules and real validation molecules.
        decoys = pd.DataFrame({"library": ["test"] * 8 + ["validation"] * len(validation),
                               "CatalogID": ordinary.CatalogID.head(8).tolist() + validation.CatalogID.tolist()})
        decoys.to_csv(reference / "ndal_decoys.csv", index=False)
        refs.to_csv(reference / "external_references.csv", index=False)
        docking.to_csv(reference / "docking_cnn_vs.csv", index=False)
        for name, table in tables.items():
            table.to_csv(work / "tables" / f"training_{name}.csv", index=False)
        cfg = copy.deepcopy(base)
        cfg["paths"] = {"raw": str(raw), "reference": str(reference), "work": str(work)}
        cfg["stage1"]["docking_table"] = str(reference / "docking_cnn_vs.csv")
        (runroot / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        ws = Workspace.from_config(cfg)
        # Include all external references, including those omitted from a fit recipe.
        comp = compounds.build(ws, cfg, list(tables.values()) + [refs[["SMILES"]]])
        if len(comp) < len(query):
            raise ValueError("Compound ledger unexpectedly lost query rows")
        ctx = fitting.Context(ws, cfg)
        for method in (ctx.delml_rows, ctx.ndal_rows):
            _, labels = method()
            if (labels == 0).sum() < 200 or (labels == 1).sum() < 32:
                raise ValueError("Fixture context does not exercise Kumo's balanced orientation sample")
    source_files = [src.reference / f"training_set_{name}.csv" for name in tables]
    source_files += [src.reference / "external_references.csv", src.reference / "docking_cnn_vs.csv", src.reference / "al_smiles_corrections.csv", src.raw / io.AL_FILE, src.raw / io.LIBRARY_ZIP]
    _json(root / "fixture.json", {"purpose": "determinism fixture; not a scientific benchmark",
        "source_root": str(source), "selected_source_rows": selected,
        "source_hashes": {str(p): cache.file_hash(p) for p in source_files},
        "query_ids": query.CatalogID.tolist(), "query_smiles": query.SMILES.tolist(),
        "actual_al_labels": chosen_al.to_dict(orient="records"),
        "counts": {"negative_base": args.negatives, "positive_base": args.positives,
                   "query": len(query), "references": len(refs)},
        "batch_size": args.batch_size, "source_script": cache.file_hash(__file__),
        "run_input_hashes": {run: {str(p.relative_to(root / run)): cache.file_hash(p)
            for p in sorted((root / run).rglob("*")) if p.is_file()} for run in ("A", "B")}})
    print(root / "fixture.json")


def execution_report(cfg, *, cpu_stage=False):
    import platform
    import pgk2delml
    def command(cmd):
        try:
            p = subprocess.run(cmd, text=True, capture_output=True, timeout=10)
            return {"exit_code": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"unavailable": str(exc)}
    source_commit = command(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    if source_commit.get("exit_code") == 0 and source_commit.get("stdout"):
        source_commit.update(revision=source_commit["stdout"], method="git")
    elif os.environ.get("PGK2_SOURCE_REVISION"):
        source_commit = {"revision": os.environ["PGK2_SOURCE_REVISION"],
                         "method": "PGK2_SOURCE_REVISION", "git": source_commit}
    actual = copy.deepcopy(cfg)
    if cpu_stage:
        actual.setdefault("reproducibility", {})["device"] = "cpu"
    runtime = cache.runtime_identity(actual)
    if runtime.get("torch") is not None:
        import torch
        runtime["torch"].update(cudnn_version=torch.backends.cudnn.version(), torch_git_version=torch.version.git_version)
    return {"requested_device": reproducibility.resolve(cfg)["device"], "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "pid": os.getpid(), "module_path": pgk2delml.__file__,
        "source_commit": source_commit,
        "source_files": cache.source_identity(__file__, fitting.__file__, models.__file__, features.__file__),
        "runtime": runtime,
        "software": cache.software("numpy", "pandas", "rdkit", "scikit-learn", "lightgbm", "xgboost", "sdm", "chemprop", "minimol", "atom-jepa"),
        "thread_environment": {k: v for k, v in os.environ.items() if k in {
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "SLURM_CPUS_PER_TASK", "CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES"}},
        "nvidia_smi": command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])}


def parameter_placement(model):
    if not callable(getattr(model, "parameters", None)):
        return {"devices": [], "dtypes": [], "parameter_count": 0}
    parameters = list(model.parameters())
    return {"devices": sorted({str(p.device) for p in parameters}),
            "dtypes": sorted({str(p.dtype) for p in parameters}),
            "parameter_count": sum(p.numel() for p in parameters)}


def _diagnostics(directory):
    directory.mkdir(parents=True, exist_ok=True)
    def save(payload):
        details = {}
        for key, value in payload.items():
            if isinstance(value, np.ndarray):
                name = f"run_{payload['run']}_{key}.npy"
                np.save(directory / name, value, allow_pickle=False)
                details[key] = {"file": name, **cache.array_identity(value)}
            else:
                details[key] = value
        _json(directory / f"run_{payload['run']}.json", details)
    return save


def verify_inputs(root, run, fixture):
    runroot = Path(root) / run
    for relative, expected in fixture["run_input_hashes"][run].items():
        try:
            actual = cache.file_hash(runroot / relative)
        except OSError as exc:
            raise RuntimeError(f"Frozen fixture input missing: {relative}") from exc
        if actual != expected:
            raise RuntimeError(f"Frozen fixture input changed: {relative}")


def worker(args):
    root = Path(args.root).resolve()
    runroot = root / args.run
    cfg = load_config(runroot / "config.yaml")
    ws = Workspace.from_config(cfg)
    reproducibility.configure(cfg)
    fixture = json.loads((root / "fixture.json").read_text())
    extra = {}
    verify_inputs(root, args.run, fixture)
    if args.stage == "fingerprints":
        if args.reuse_only:
            features.chem.compute_fingerprints = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Unexpected fingerprint recomputation"))
        features.build_fingerprints(ws, steps.FINGERPRINTS, cfg["n_jobs"])
    elif args.stage == "encoder":
        from pgk2delml.embeddings import __main__ as embeddings
        factory = embeddings.encoders.ENCODERS[args.model]
        directory = ws.work / "diagnostics/encoders" / args.model
        directory.mkdir(parents=True, exist_ok=True)
        def audited_factory(batch_size, *, cfg=None):
            encode = factory(batch_size, cfg=cfg)
            extra["actual_model_parameters"] = parameter_placement(getattr(encode, "cache_model", None))
            count = 0
            def audited(smiles):
                nonlocal count
                if args.reuse_only:
                    raise RuntimeError("Unexpected embedding recomputation")
                raw = np.asarray(encode(smiles))
                extra["actual_model_parameters"] = parameter_placement(getattr(encode, "cache_model", None))
                np.save(directory / f"raw_{count:08d}.npy", raw, allow_pickle=False)
                for name, fn in (("nan", np.isnan), ("positive_infinity", np.isposinf), ("negative_infinity", np.isneginf)):
                    np.save(directory / f"raw_{count:08d}_{name}_mask.npy", fn(raw), allow_pickle=False)
                failed = getattr(encode, "failures", {})
                _json(directory / f"raw_{count:08d}.json", {"smiles": smiles, "failure_codes": [failed.get(s) for s in smiles]})
                audited.failures = failed
                count += 1
                return raw
            audited.__dict__.update(encode.__dict__)
            return audited
        embeddings.encoders.ENCODERS[args.model] = audited_factory
        embeddings.main([args.model, "--work", str(ws.work), "--config", str(runroot / "config.yaml"),
                         "--batch-size", str(fixture["batch_size"])])
    elif args.stage in {"trees", "kumo", "kumo-isolation"}:
        ctx = fitting.Context(ws, cfg)
        ensembles = ["delml", "ndal"] if args.stage == "trees" else ["kumo"]
        original_tree, original_kumo = models.fit_tree, models.KumoTabular
        if args.reuse_only:
            models.fit_tree = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Unexpected tree fit"))
        for ensemble in ensembles:
            jobs = ["ecfp4"] if args.stage == "kumo-isolation" else fitting.list_jobs(ensemble, cfg)
            for job in jobs:
                output = ws.work / "isolation/preds" if args.stage == "kumo-isolation" else None
                diag = ws.work / "diagnostics" / args.stage / ensemble / job
                if ensemble == "kumo":
                    _, X, y = fitting._prepare_job(ctx, ensemble, job)
                    ok = ~cache.missing_rows(X)
                    if (y[ok] == 0).sum() < 200 or (y[ok] == 1).sum() < 32:
                        raise ValueError(f"{job}: need >=200 usable negatives and >=32 positives")
                    if not args.reuse_only:
                        base_rows, _ = ctx.delml_base()
                        base_X = features.load(ws, job, base_rows, cfg=cfg)
                        context_rows = base_rows[~cache.missing_rows(base_X)]
                        if len(context_rows) > cfg["delml"]["kumo_max_context"]:
                            raise ValueError("Fixture unexpectedly exceeds production Kumo context cap")
                        al_rows, _ = trainsets.al_training_rows(ctx.al, ctx.al_test_rows, cfg["al"]["positive_weight_delml"])
                        context_rows = np.r_[context_rows, al_rows]
                        if not np.array_equal(features.load(ws, job, context_rows, cfg=cfg), X, equal_nan=True):
                            raise ValueError("Context row reconstruction differs from production _prepare_job")
                        diag.mkdir(parents=True, exist_ok=True)
                        np.save(diag / "source_compound_rows.npy", context_rows, allow_pickle=False)
                        np.save(diag / "fit_compound_rows.npy", context_rows[ok], allow_pickle=False)
                        np.save(diag / "training_labels.npy", y, allow_pickle=False)
                        np.save(diag / "training_features.npy", X, allow_pickle=False)
                    def kumo_factory(*a, **kwargs):
                        if args.reuse_only:
                            raise RuntimeError("Unexpected Kumo fit")
                        return original_kumo(*a, diagnostics=_diagnostics(diag), **kwargs)
                    models.KumoTabular = kumo_factory
                fitting.run_job(ctx, ensemble, job, out_dir=output,
                                raw_out_dir=ws.work / "raw_predictions" / args.stage / ensemble)
        models.fit_tree, models.KumoTabular = original_tree, original_kumo
    elif args.stage == "select":
        ctx = fitting.Context(ws, cfg)
        scores = steps.build_scores(ws, cfg)
        ecfp = features.load(ws, "ecfp4", np.arange(ctx.n_test), cfg=cfg)
        final, pool = selection.select_final(scores, ecfp, cfg)
        out = ws.sub("acceptance")
        for key, value in vars(scores).items():
            np.save(out / f"{key}.npy", value, allow_pickle=False)
        np.save(out / "shortlist.npy", pool, allow_pickle=False)
        np.save(out / "selected_rows.npy", np.asarray(final, dtype=np.int64), allow_pickle=False)
        selection.score_table(scores, final, pool, ctx.test_ids, ctx.al).to_csv(out / "scored.csv", index=False)
        _json(out / "selected_ids.json", ctx.test_ids[final].tolist())
        from pgk2delml.ensembles import delml_score
        combined = delml_score(fitting.load_predictions(ws, "delml", cfg), fitting.load_predictions(ws, "kumo", cfg), cfg["delml"]["classical_weight"])
        for key, value in combined.items():
            np.save(out / f"ensemble_{key}.npy", value, allow_pickle=False)
    else:
        raise ValueError(args.stage)
    report_name = args.stage + ("_" + args.model if args.model else "") + ("_reuse" if args.reuse_only else "")
    _json(runroot / "reports" / f"{report_name}.json", {**execution_report(cfg, cpu_stage=args.stage in {"fingerprints", "trees", "select"}), **extra})


def normalized(value, runroot):
    """Normalize only workspace locations; computation/profile/weights remain exact."""
    if isinstance(value, dict):
        return {str(k).replace(str(runroot), "<RUN>"): normalized(v, runroot) for k, v in value.items()}
    if isinstance(value, list):
        return [normalized(v, runroot) for v in value]
    return value.replace(str(runroot), "<RUN>") if isinstance(value, str) else value


def compare_runs(args):
    root = Path(args.root).resolve()
    left, right = root / "A", root / "B"
    fixture = json.loads((root / "fixture.json").read_text())
    for run in ("A", "B"):
        verify_inputs(root, run, fixture)
    checks = {}
    # Compare every native saved array, including raw encoder chunks, true raw
    # Kumo probabilities/orientation samples, tree probabilities, and selection.
    a_files = {p.relative_to(left / "work") for p in (left / "work").rglob("*.npy")}
    b_files = {p.relative_to(right / "work") for p in (right / "work").rglob("*.npy")}
    checks["array_file_set"] = {"equal": a_files == b_files and bool(a_files),
                                "only_a": sorted(map(str, a_files - b_files)), "only_b": sorted(map(str, b_files - a_files))}
    for name in sorted(a_files & b_files):
        a, b = (np.load(p / "work" / name, allow_pickle=False) for p in (left, right))
        checks[str(name)] = compare(a, b, atol=args.atol, rtol=args.rtol)
    a_json = {p.relative_to(left / "work") for p in (left / "work").rglob("*.json")}
    b_json = {p.relative_to(right / "work") for p in (right / "work").rglob("*.json")}
    checks["json_file_set"] = {"equal": a_json == b_json, "only_a": sorted(map(str, a_json - b_json)), "only_b": sorted(map(str, b_json - a_json))}
    for name in sorted(a_json & b_json):
        a, b = (normalized(json.loads((p / "work" / name).read_text()), p) for p in (left, right))
        # Tolerance mode permits only array values to differ, not row/seed/mask
        # metadata. Exact manifests bind their own different output hashes.
        if args.atol or args.rtol:
            if str(name).endswith(".manifest.json"):
                for data in (a, b):
                    data.get("output", {}).pop("sha256", None)
        checks[str(name)] = {"equal": a == b}
    for name in ("compounds.csv", "acceptance/scored.csv"):
        paths = [p / "work" / name for p in (left, right)]
        checks[name] = {"equal": all(p.is_file() for p in paths) and paths[0].read_bytes() == paths[1].read_bytes()}
    expected = ["fingerprints", *[f"encoder_{m}" for m in ENCODERS], "kumo-isolation", "trees", "kumo", "select"]
    checks["all_stages_completed"] = {"equal": all((p / "reports" / f"{stage}.json").is_file() for p in (left, right) for stage in expected)}
    reuse_checks = {}
    for stage in expected[:-1]:
        original, reuse = (left / "reports" / f"{stage}{suffix}.json" for suffix in ("", "_reuse"))
        valid = original.is_file() and reuse.is_file()
        if valid:
            a_report, r_report = (json.loads(p.read_text()) for p in (original, reuse))
            valid = a_report["pid"] != r_report["pid"]
        reuse_checks[stage] = bool(valid)
    checks["verified_reuse_in_fresh_processes"] = {"equal": all(reuse_checks.values()), "stages": reuse_checks}
    report = {"contract": "tolerance" if args.atol or args.rtol else "exact native bytes",
              "equal": all(c["equal"] for c in checks.values()), "checks": checks,
              "fixture": cache.file_hash(root / "fixture.json")}
    _json(root / "comparison.json", report)
    print(json.dumps({"equal": report["equal"], "checks": len(checks), "failed": [k for k, v in checks.items() if not v["equal"]]}, indent=2))
    return 0 if report["equal"] else 1


def launch(args):
    stage = args.stage
    stages = [("encoder", model) for model in args.models] if stage == "encoders" else [(stage, None)]
    for worker_stage, model in stages:
        key = model.upper() if model else ("KUMO" if worker_stage in {"kumo", "kumo-isolation"} else "CORE")
        python = os.environ.get(f"PGK2_PY_{key}", sys.executable)
        cmd = [python, str(Path(__file__).resolve()), worker_stage, "--root", str(Path(args.root).resolve()),
               "--run", args.run, "--worker"]
        if model:
            cmd += ["--model", model]
        if args.reuse_only:
            cmd += ["--reuse-only"]
        print("launch:", " ".join(cmd), flush=True)
        subprocess.run(cmd, env=dict(os.environ, PYTHONPATH=str(ROOT / "src")), check=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="stage", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--root", required=True, help="new fixture root; creates A and B")
    prep.add_argument("--source-root", required=True, help="original repository with real curated/raw inputs")
    prep.add_argument("--negatives", type=int, default=256)
    prep.add_argument("--positives", type=int, default=40)
    prep.add_argument("--n-query", type=int, default=96)
    prep.add_argument("--n-jobs", type=int, default=8)
    prep.add_argument("--batch-size", type=int, default=32)
    prep.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cuda")
    prep.add_argument("--atomjepa-checkpoint")
    for name in ("fingerprints", "encoders", "encoder", "kumo-isolation", "trees", "kumo", "select"):
        stage = sub.add_parser(name)
        stage.add_argument("--root", required=True)
        stage.add_argument("--run", required=True, choices=["A", "B"])
        stage.add_argument("--reuse-only", action="store_true")
        stage.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
        stage.add_argument("--model", choices=ENCODERS)
        stage.add_argument("--models", nargs="+", choices=ENCODERS, default=ENCODERS)
    comp = sub.add_parser("compare")
    comp.add_argument("--root", required=True)
    comp.add_argument("--atol", type=float, default=0)
    comp.add_argument("--rtol", type=float, default=0)
    args = ap.parse_args(argv)
    if args.stage == "prepare":
        if args.negatives < 256 or args.positives < 32 or not 64 <= args.n_query <= 128 or args.n_jobs < 1 or args.batch_size < 1:
            ap.error("fixture needs >=256 negatives, >=32 positives, 64–128 queries and positive job/batch counts")
        prepare(args)
        return 0
    if args.stage == "compare":
        if args.atol < 0 or args.rtol < 0:
            ap.error("tolerances must be nonnegative")
        return compare_runs(args)
    if args.stage == "encoder" and not args.model:
        ap.error("encoder requires --model")
    if args.worker:
        return worker(args) or 0
    return launch(args)


if __name__ == "__main__":
    sys.exit(main())
