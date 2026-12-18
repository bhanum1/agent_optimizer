"""Build a held-out panel from a PubChem compound export.

The export lists compounds by InChI, not SMILES, and includes salts, mixtures and
formulations. A retrosynthesis target is one molecule, so this keeps only the
single-component compounds whose InChI round-trips through RDKit to a SMILES that
parses back to the same heavy-atom count, and drops everything else. Nothing is
stripped or repaired: a compound either survives unchanged or it is not a target.

    .venv/bin/python prepare_pubchem.py <export.csv> pubchem_targets.csv

The export needs a `pubchem_cid` and an `inchi` column; the CID becomes the panel
id, so the panel is traceable back to PubChem one row at a time. Unlike the
PaRoutes panels this is not a seeded draw: every compound that passes is kept.

A panel of this size does not fit one node's wall time, so `--shards` also writes
the panel split into equal numbered pieces, each a panel in its own right:

    .venv/bin/python prepare_pubchem.py <export.csv> pubchem_targets.csv --shards 96

Shards are contiguous slices, so the pieces concatenate back into the panel in
order, and each one is evaluated as its own case with its own `targets.csv`.
"""

import argparse
import csv
import hashlib
from pathlib import Path

from rdkit import Chem, RDLogger

FIELDS = ["id", "tier", "heavy_atoms", "smiles"]


def target(cid, inchi):
    """The panel row for one exported compound, or the reason it is not a target.

    The round trip is the filter: the evaluator reads SMILES and rechecks the heavy-atom
    count, so a compound that does not survive InChI to SMILES and back is not a target
    here however well it reads as an InChI."""
    mol = Chem.MolFromInchi(inchi)
    if mol is None:
        return "unparsable"
    smiles = Chem.MolToSmiles(mol)
    if "." in smiles:
        return "multi-component"
    again = Chem.MolFromSmiles(smiles)
    if again is None or again.GetNumHeavyAtoms() != mol.GetNumHeavyAtoms():
        return "unparsable"
    return {"id": f"PUBCHEM-{cid}", "tier": "Heldout",
            "heavy_atoms": mol.GetNumHeavyAtoms(), "smiles": smiles}


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the PubChem export CSV")
    parser.add_argument("output", type=Path)
    parser.add_argument("--shards", type=int, default=0,
                        help="also write the panel split into this many numbered pieces")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")

    with args.source.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"pubchem_cid", "inchi"} - set(reader.fieldnames or [])
        if missing:
            parser.error(f"{args.source} has no {', '.join(sorted(missing))} column")
        exported = [(row["pubchem_cid"], row["inchi"]) for row in reader]
    print(f"{args.source.name}: {len(exported)} compounds, "
          f"sha256 {hashlib.sha256(args.source.read_bytes()).hexdigest()}")

    rows, dropped = [], {"unparsable": 0, "multi-component": 0, "duplicate": 0}
    seen = set()
    for cid, inchi in exported:
        row = target(cid, inchi)
        if isinstance(row, str):
            dropped[row] += 1
        elif row["smiles"] in seen:
            # Two CIDs can carry the same structure; the evaluator keys on the id, so a
            # duplicate would be searched twice and counted twice in the coverage.
            dropped["duplicate"] += 1
        else:
            seen.add(row["smiles"])
            rows.append(row)
    if not rows:
        parser.error("No compound of the export survived the filters")
    for reason, count in dropped.items():
        print(f"dropped {count} {reason}")

    sizes = sorted(row["heavy_atoms"] for row in rows)
    print(f"{args.output}: {len(rows)} targets, heavy atoms {sizes[0]}-{sizes[-1]} "
          f"(median {sizes[len(sizes) // 2]}), sha256 {write(args.output, rows)}")

    if args.shards:
        if not 1 <= args.shards <= len(rows):
            parser.error(f"Expected a shard count between 1 and {len(rows)}")
        width = max(3, len(str(args.shards - 1)))
        size = -(-len(rows) // args.shards)
        if size * (args.shards - 1) >= len(rows):
            parser.error(f"{args.shards} shards of {len(rows)} targets would leave the last one empty")
        for index in range(args.shards):
            piece = rows[index * size:(index + 1) * size]
            path = args.output.with_name(f"{args.output.stem}-{index:0{width}d}.csv")
            digest = write(path, piece)
            print(f"{path.name}: {len(piece)} targets, sha256 {digest}")


if __name__ == "__main__":
    main()
