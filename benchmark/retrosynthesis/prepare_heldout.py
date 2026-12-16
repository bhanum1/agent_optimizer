"""Draw a held-out panel from the PaRoutes n=5 v2 targets.

The Edison report evaluates its evolved rescorer on all 10,000 targets of
PaRoutes n = 5 v2, with the same ZINC stock and USPTO models used in training,
so the panel needs no new assets, only a target list. The list is
`targets_n5.txt` of Zenodo record 7341155 (one SMILES per line, Apache-2.0).

    .venv/bin/python prepare_heldout.py <targets_n5.txt> heldout_targets.csv --count 1000

The draw is a seeded sample of line indices, and each `id` carries the 0-based
line index of the original file, so the panel is reconstructible from the source
list and the seed alone. `tier` exists only because the panel schema has it;
PaRoutes targets are not tiered.
"""

import argparse
import csv
import hashlib
import random
from pathlib import Path

from rdkit import Chem, RDLogger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="targets_n5.txt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")

    data = args.source.read_bytes()
    lines = [line.strip() for line in data.decode().splitlines() if line.strip()]
    if len(lines) != len(set(lines)):
        raise ValueError("Duplicate SMILES in the source list")
    if not 1 <= args.count <= len(lines):
        parser.error(f"Expected a count between 1 and {len(lines)}")
    print(f"{args.source.name}: {len(lines)} targets, "
          f"sha256 {hashlib.sha256(data).hexdigest()}")

    chosen = sorted(random.Random(args.seed).sample(range(len(lines)), args.count))
    rows = []
    for index in chosen:
        smiles = lines[index]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Line {index}: RDKit cannot parse {smiles}")
        rows.append({"id": f"PAROUTES-N5-{index:05d}", "tier": "Heldout",
                     "heavy_atoms": mol.GetNumHeavyAtoms(), "smiles": smiles})

    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "tier", "heavy_atoms", "smiles"])
        writer.writeheader()
        writer.writerows(rows)
    sizes = sorted(r["heavy_atoms"] for r in rows)
    print(f"{args.output}: {len(rows)} targets, seed {args.seed}, "
          f"heavy atoms {sizes[0]}-{sizes[-1]} (median {sizes[len(sizes) // 2]}), "
          f"sha256 {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
