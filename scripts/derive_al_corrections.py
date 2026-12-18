"""Derive the SMILES corrections of the active-learning file from the raw files alone.

    python scripts/derive_al_corrections.py --check          # compare with data/reference/al_smiles_corrections.csv
    python scripts/derive_al_corrections.py --out table.csv  # write the derived table

The organisers' AL file has ten SMILES that differ from the library SMILES of the same CatalogID (all labelled 0). The corrected SMILES are the library ones.
"""
import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def derive(raw: Path) -> pd.DataFrame:
    with zipfile.ZipFile(raw / "Val-Test-set.zip") as z:
        lib = pd.read_csv(z.open("Val-Test-set/PGK2_Test_split.csv"), encoding="latin-1").drop_duplicates("CatalogID").set_index("CatalogID").SMILES
    al = pd.read_csv(raw / "active_learning_data.csv")
    al.columns = ["CatalogID" if str(c).endswith("CatalogID") else c for c in al.columns]   # tolerate a stray header prefix
    al = al.drop_duplicates("CatalogID").set_index("CatalogID")
    differs = al.RDKit_SMILES.ne(lib.reindex(al.index))
    return pd.DataFrame({"CatalogID": al.index[differs], "SMILES": lib.reindex(al.index[differs]).to_numpy()})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    table = derive(Path(args.raw))
    if args.out:
        table.to_csv(args.out, index=False)
    if args.check:
        frozen = pd.read_csv(ROOT / "data" / "reference" / "al_smiles_corrections.csv")
        same = dict(zip(table.CatalogID, table.SMILES)) == dict(zip(frozen.CatalogID, frozen.SMILES))
        print(f"derived {len(table)} corrections, frozen table {len(frozen)}: {'identical' if same else 'DIFFERENT'}")
        return 0 if same else 1
    if not args.out:
        print(table.to_csv(index=False), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
