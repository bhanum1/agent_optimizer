"""Ligand-selection tasks on measured binding-affinity libraries (the Gorantla et al. active-learning sets).

Each dataset is a library of molecules with a measured affinity: choosing a molecule to "run" is
reading its assay value. The data is from Gorantla et al., J. Chem. Inf. Model. 64(6):1955-1965
(2024), "Benchmarking Active Learning Protocols for Ligand-Binding Affinity Prediction", whose
four sets are USP7 and Mpro (pIC50) and D2R (pKi), all measured, and TYK2 (computed free energies
converted to Ki), which is not measured and is therefore not offered here.

Data is not in git: put the repository's CSVs in benchmark/third_party/gorantla/, or set
AOBENCH_LIGAND_DATA.

A molecule is placed in the search space by its physicochemical descriptors (RDKit), and the
library is a candidates file, so a campaign picks library rows and never repeats one. Molecules
that share a descriptor vector cannot be told apart by a point in that space, so only the first
of each is kept: the library is a little smaller than the published file (USP7: 3648 of 4535).

Two information modes per dataset:
- `<key>`: the agent sees the target, the descriptor names and each molecule's SMILES (an extra
  column of candidates.csv that `aopt` ignores and the agent's own code can read).
- `<key>_blind`: descriptors are v0.., the objective is y, and nothing is said about chemistry.

The harness minimizes internally (y = -affinity); the agent maximizes the affinity it is shown.
"""
from __future__ import annotations

import csv
import io
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(os.environ.get("AOBENCH_LIGAND_DATA",
                           Path(__file__).resolve().parents[2] / "third_party" / "gorantla"))

# (RDKit descriptor, column name, what it is) -- interpretable, and the named mode shows these words.
DESCRIPTORS = [
    ("MolWt", "mol_weight", "molecular weight (Da)"),
    ("MolLogP", "clogp", "calculated octanol/water partition coefficient"),
    ("TPSA", "tpsa", "topological polar surface area (A^2)"),
    ("NumHDonors", "h_donors", "hydrogen-bond donors"),
    ("NumHAcceptors", "h_acceptors", "hydrogen-bond acceptors"),
    ("NumRotatableBonds", "rotatable_bonds", "rotatable bonds"),
    ("RingCount", "rings", "rings"),
    ("NumAromaticRings", "aromatic_rings", "aromatic rings"),
    ("FractionCSP3", "fraction_sp3", "fraction of carbons that are sp3"),
    ("NumHeteroatoms", "heteroatoms", "heteroatoms"),
    ("HeavyAtomCount", "heavy_atoms", "heavy (non-hydrogen) atoms"),
    ("qed", "qed", "quantitative estimate of drug-likeness, 0 to 1"),
]


@dataclass(frozen=True)
class LigandSpec:
    csv: str  # file in DATA
    target: str  # the protein, for PROBLEM.md
    about: str  # one line on the target
    unit: str  # what the affinity is
    budget: int = 200
    parallel: int = 1
    beta: float = 0.0  # a library of measured values is deterministic


@dataclass(frozen=True)
class Evaluation:
    y: float
    y_true: float
    elapsed: float = 0.0


LIGANDS = {
    "usp7": LigandSpec("USP7_final.csv", "USP7", "ubiquitin-specific protease 7, a deubiquitinase and "
                       "an oncology target acting through the p53/MDM2 axis", "pIC50"),
    "mpro": LigandSpec("Mpro_final.csv", "Mpro", "the SARS-CoV-2 main protease, an antiviral target",
                       "pIC50", budget=100),
    "d2r": LigandSpec("D2R_final.csv", "D2R", "the dopamine D2 receptor, a GPCR and a neuroscience target",
                      "pKi", budget=150),
}


@lru_cache(maxsize=8)
def _descriptors(smiles: tuple[str, ...]) -> list[list[float]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    functions = [getattr(Descriptors, name) for name, _, _ in DESCRIPTORS]
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"RDKit could not parse SMILES {s!r}")
        out.append([round(float(f(mol)), 4) for f in functions])
    return out


class LigandTask:
    def __init__(self, key: str, seed: int = 0):
        self.blind = key.endswith("_blind")
        self.spec = LIGANDS[key.removesuffix("_blind")]
        self.name, self.seed = key, int(seed)
        with open(DATA / self.spec.csv, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        points = _descriptors(tuple(r["SMILES"] for r in rows))
        # A molecule is reached through its descriptors, so two molecules with identical descriptors
        # (isomers, mostly) are one point: keep the first of each, in the library's own order, so that
        # every row of the library can be selected and none is silently shadowed by an earlier one.
        self.points, self.smiles, self.values, self.top_2p, self.top_5p = [], [], [], [], []
        seen: set[tuple] = set()
        for r, p in zip(rows, points):
            if tuple(p) in seen:
                continue
            seen.add(tuple(p))
            self.points.append(p)
            self.smiles.append(r["SMILES"])
            self.values.append(-float(r["affinity"]))  # minimized
            self.top_2p.append(r.get("top_2p") == "True")
            self.top_5p.append(r.get("top_5p") == "True")
        self.shadowed = len(rows) - len(self.points)
        self.columns = [f"v{i}" for i in range(len(DESCRIPTORS))] if self.blind else \
            [name for _, name, _ in DESCRIPTORS]
        self.objective = "y" if self.blind else "affinity"
        self.f_opt = min(self.values)
        self.dim = len(DESCRIPTORS)

    # ---- the starting files of a campaign (aobench.agent uses these instead of the BBOB ones) ----
    def problem_yaml(self) -> str:
        lines = ["name: problem", f"objective: {{name: {self.objective}, direction: maximize}}", "variables:"]
        for i, name in enumerate(self.columns):
            lo = min(p[i] for p in self.points)
            hi = max(p[i] for p in self.points)
            lines.append(f"  - {{name: {name}, type: continuous, low: {lo}, high: {hi}}}")
        lines += ["noise: {present: false, replicates_allowed: false}", "candidates: candidates.csv",
                  f"budget: {self.spec.budget}", f"parallel: {self.spec.parallel}", f"seed: {self.seed}"]
        return "\n".join(lines) + "\n"

    def files(self) -> dict[str, str]:
        """candidates.csv: the library. In the named mode it carries a `smiles` column, which `aopt`
        ignores (it parses only variable columns) and the agent's own code may read."""
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(self.columns + ([] if self.blind else ["smiles"]))
        for i, p in enumerate(self.points):
            w.writerow(p + ([] if self.blind else [self.smiles[i]]))
        return {"candidates.csv": buf.getvalue()}

    def problem_md(self) -> str:
        n, b, s = len(self.values), self.spec.budget, self.spec
        rules = (f"Only the {n} molecules listed in `candidates.csv` can be tested, and each is tested at "
                 "most once. A row of `candidates.csv` is one molecule; its row number is written in the "
                 "`candidate` column of `data.csv`.\n\n"
                 "The assay is deterministic here: the same molecule always gives the same value.\n\n"
                 f"Molecules are tested {'one at a time' if s.parallel == 1 else f'{s.parallel} at a time'}. "
                 f"The budget is {b} assays, with no earlier data. The result is the highest "
                 f"`{self.objective}` measured.\n")
        if self.blind:
            return (f"# Problem\n\nMaximize `y`, a black-box function of {self.dim} continuous variables "
                    f"`v0`..`v{self.dim - 1}`.\n\nThe objective's identity and the meaning of the variables "
                    "are withheld: there is no domain knowledge about it.\n\n"
                    f"The {n} points that can be evaluated are listed in `candidates.csv`.\n\n"
                    "## Rules\n\n" + rules)
        lines = "\n".join(f"- `{name}`: {about}" for _, name, about in DESCRIPTORS)
        return (f"# Problem\n\nFind the strongest binder of **{s.target}** in a library of {n} molecules, by "
                f"choosing which to send to the assay.\n\n## The target\n\n{s.target} is {s.about}. The "
                f"measured quantity is `{self.objective}` ({s.unit}; higher is a stronger binder), from "
                "published assays.\n\n## Variables\n\nEach molecule is placed by its computed "
                f"physicochemical descriptors:\n\n{lines}\n\nThese descriptors are how a point in the "
                "search space maps to a molecule, and they are not the whole molecule: `candidates.csv` "
                "also has a `smiles` column with each molecule's structure, which you may read and use in "
                "your own code (`aopt` itself ignores that column).\n\n## Rules\n\n" + rules)

    # ---- measuring -------------------------------------------------------------------------------
    def evaluate_row(self, row: dict) -> Evaluation:
        """The measured affinity of a data.csv row, as a value to minimize."""
        index = (row.get("candidate") or "").strip()
        if index == "":
            raise RuntimeError(f"row {row.get('id')} has no candidate index: it is not a library molecule")
        v = self.values[int(index)]
        return Evaluation(v, v)

    def shown(self, y: float) -> float:
        """What is written in data.csv for an internal (minimized) value: the affinity itself."""
        return -y
