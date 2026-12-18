"""Command line interface: ``pgk2delml <step> [options]``.

Steps (run in this order; see docs/PIPELINE.md)::

    prepare      training tables + compound table
    features     RDKit fingerprints and descriptors
    embeddings   (separate environments) python -m pgk2delml.embeddings <model>
    fit          one ensemble member or a whole ensemble: delml | kumo | ndal
    select       shortlist, final 50, whole-library score file
    verify       check a score file against a reference or SHA-256
    preflight    verify scoring input artifacts before a run
    jobtype      print whether a YAML file is a training or an inference job
    score        score a new SMILES library and select compounds: score library | features | fit | select (docs/SCORING.md)
    jobs         list the jobs of an ensemble (for SLURM arrays)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Workspace, load_config


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="pgk2delml", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML configuration (default configs/default.yaml)")
    ap.add_argument("--mode", choices=["exact", "rederive"], help="override the mode of the configuration")
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("jobtype", help="print the job type of the YAML given with --config: training or inference")
    sub.add_parser("prepare")
    sub.add_parser("features")
    p = sub.add_parser("fit")
    p.add_argument("ensemble", choices=["delml", "kumo", "ndal"])
    p.add_argument("--only-available", action="store_true", help="skip jobs whose feature matrix is not computed yet")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--job", help="job name, see `pgk2delml jobs`")
    g.add_argument("--index", type=int, help="job index (SLURM_ARRAY_TASK_ID)")
    p = sub.add_parser("jobs")
    p.add_argument("ensemble", choices=["delml", "kumo", "ndal"])
    sub.add_parser("select")
    p = sub.add_parser("verify")
    p.add_argument("reference", nargs="?", help="reference submission CSV (CatalogID,Score,Sel_50)")
    p.add_argument("--new", help="pipeline output (default work/output/test_submission.csv)")
    p.add_argument("--sha256", help="expected SHA-256 of the output file")
    p = sub.add_parser("preflight", help="verify required data artifacts")
    p.add_argument("--manifest", type=Path, help="alternative input checksum manifest")
    p = sub.add_parser("score", help="score a new SMILES library and select compounds (settings in configs/score.yaml, docs/SCORING.md)")
    p.add_argument("stage", choices=["check", "workdir", "library", "features", "fit", "select"])
    p.add_argument("target", nargs="?", choices=["delml", "ndal", "kumo"], help="fit: the ensemble")
    p.add_argument("--settings", help="settings YAML (default configs/score.yaml)")
    p.add_argument("--only-available", action="store_true", help="fit: skip members whose feature matrix is not computed yet")
    g2 = p.add_mutually_exclusive_group()
    g2.add_argument("--job", help="fit: one member, see `pgk2delml jobs`")
    g2.add_argument("--index", type=int, help="fit: member index (SLURM_ARRAY_TASK_ID)")
    args = ap.parse_args(argv)
    if args.step == "jobtype":
        from . import jobs
        from .config import REPO_ROOT

        print(jobs.job_type(args.config or REPO_ROOT / "configs" / "default.yaml"))
        return
    if args.step == "score":
        from .scoring import settings as score_settings, steps as score_steps

        st = score_settings.load(args.settings)
        if args.stage == "check":
            score_settings.check_inputs(st)
            print(f"library {st.library} | n_select {st.n_select} | output {st.output}")
        elif args.stage == "workdir":
            score_settings.check_paths(st)
            print(st.work)
        elif args.stage == "library":
            score_steps.prepare_library(st)
        elif args.stage == "features":
            score_steps.make_features(st)
        elif args.stage == "fit":
            if not args.target:
                ap.error("score fit needs the ensemble: delml, ndal or kumo")
            score_steps.fit(st, args.target, args.job, args.index, args.only_available)
        else:
            score_steps.select(st)
        return

    if args.step == "verify" and args.reference is None and args.sha256 is None:
        ap.error("verify requires a reference CSV or --sha256")
    cfg = load_config(args.config)
    if args.mode:
        cfg["mode"] = args.mode
    ws = Workspace.from_config(cfg)
    if args.step == "preflight":
        from . import preflight

        try:
            result = preflight.check_inputs(ws, cfg, args.manifest)
        except (OSError, ValueError) as exc:
            ap.exit(1, f"preflight: {exc}\n")
        print(json.dumps(result, indent=2))
        return
    from . import fitting, steps, verify

    if args.step == "prepare":
        steps.prepare(ws, cfg)
    elif args.step == "features":
        steps.make_features(ws, cfg)
    elif args.step == "fit":
        steps.fit(ws, cfg, args.ensemble, args.job, args.index, args.only_available)
    elif args.step == "jobs":
        for i, j in enumerate(fitting.list_jobs(args.ensemble, cfg)):
            print(i, j)
    elif args.step == "select":
        steps.select(ws, cfg)
    elif args.step == "verify":
        try:
            verify.main(
                args.new or str(ws.work / "output" / "test_submission.csv"),
                args.reference,
                expected_sha256=args.sha256,
            )
        except (OSError, ValueError) as exc:
            ap.exit(1, f"verify: {exc}\n")


if __name__ == "__main__":
    main()
