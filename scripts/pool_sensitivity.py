"""How much does the stage-1 shortlist change the 35 DEL-ML slots?

Repeats the DEL-ML slot selection with the shortlist replaced by sub-sets of its rankers, or by the whole unlabelled library,
and counts how many of the 35 compounds (and whether their order) are unchanged.  Needs a finished run (``pgk2delml select``).

    python scripts/pool_sensitivity.py [--config configs/default.yaml]
"""
import argparse

import numpy as np

from pgk2delml import features, fitting, selection, steps
from pgk2delml.config import Workspace, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ws = Workspace.from_config(cfg)
    ctx = fitting.Context(ws, cfg)
    s = steps.build_scores(ws, cfg)
    ecfp4 = features.load(ws, "ecfp4", np.arange(ctx.n_test))
    st, top = cfg["stage1"], selection.top_unlabelled
    parts = {"ndal": top(s.ndal, s.unlabelled, st["ndal_top"]), "ext": top(s.ext, s.unlabelled, st["ext_top"]),
             "docking": top(s.docking, s.unlabelled, st["docking_top"]), "alsim": top(s.alsim, s.unlabelled, st["al_similarity_top"])}
    full = np.logical_or.reduce(list(parts.values()))
    base = selection.delml_slots(s.delml, full, ecfp4, cfg)
    variants = {f"without {k}": np.logical_or.reduce([v for kk, v in parts.items() if kk != k]) for k in ("docking", "ext", "alsim")}
    variants["NDAL only"] = parts["ndal"]
    variants["whole unlabelled library"] = s.unlabelled.copy()
    print(f"full shortlist: {int(full.sum())} compounds")
    for name, pool in variants.items():
        slots = selection.delml_slots(s.delml, pool, ecfp4, cfg)
        print(f"{name:28s} pool {int(pool.sum()):7d}   identical slots {len(set(slots) & set(base))}/{len(base)}   same order: {slots == base}")


if __name__ == "__main__":
    main()
