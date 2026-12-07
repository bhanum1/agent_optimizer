"""Reaction-optimization tasks on fully measured high-throughput screens (the Iron Mind benchmark).

Each dataset is a lookup table of real laboratory yields: every combination of the categorical
conditions was run, so a proposed condition is "measured" by reading its yield. The datasets are
the Olympus copies used by Iron Mind (MacKnight et al. 2025, arXiv 2509.00103), whose protocol is
followed: 20 experiments, one at a time, no earlier data, score = best yield found.

Data is not in git: put each dataset's Olympus folder (data.csv, description.txt) in
benchmark/third_party/olympus/<Name>/, or set AOBENCH_REACTION_DATA.

Two information modes per dataset:
- `<key>`: the agent sees the chemicals by name and the reaction description, as Iron Mind's LLMs do.
- `<key>_blind`: names are replaced by anonymous labels, variables are v0.., the objective is y,
  and nothing is said about the chemistry (a fixed shuffle per dataset, the same for every seed).

The harness minimizes internally (y = -yield); the agent maximizes the yield it is shown.
"""
from __future__ import annotations

import csv
import io
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

DATA = Path(os.environ.get("AOBENCH_REACTION_DATA",
                           Path(__file__).resolve().parents[2] / "third_party" / "olympus"))


@dataclass(frozen=True)
class ReactionSpec:
    dataset: str  # Olympus folder name
    columns: tuple[str, ...]  # the variables, in data.csv order (the last column is the yield)
    objective: str
    budget: int = 20
    beta: float = 0.0  # lookup tables are deterministic


@dataclass(frozen=True)
class Evaluation:
    y: float
    y_true: float
    elapsed: float = 0.0


REACTIONS = {
    "buchwald_hartwig": ReactionSpec("Buchwald_Hartwig", ("base", "ligand", "aryl_halide", "additive"), "yield"),
}


class ReactionTask:
    def __init__(self, key: str, seed: int = 0):
        self.blind = key.endswith("_blind")
        self.spec = REACTIONS[key.removesuffix("_blind")]
        self.name, self.seed = key, int(seed)
        folder = DATA / self.spec.dataset
        with open(folder / "data.csv", newline="") as f:
            rows = [r for r in csv.reader(f) if r]
        self.description = (folder / "description.txt").read_text().split("====")[0].strip()
        cols = self.spec.columns
        self.choices = {c: sorted({r[i] for r in rows}) for i, c in enumerate(cols)}
        # What the agent sees: real names, or a fixed anonymous relabelling of variables and options.
        if self.blind:
            rng = random.Random(self.spec.dataset)
            self.var = {c: f"v{i}" for i, c in enumerate(cols)}
            self.label = {}
            for c in cols:
                opts = self.choices[c][:]
                rng.shuffle(opts)
                self.label[c] = {o: f"{self.var[c]}_{k}" for k, o in enumerate(opts)}
            self.objective = "y"
        else:
            self.var = {c: c for c in cols}
            # aopt forbids commas in choices: locants like 1,2,4 are written 1;2;4 (PROBLEM.md says so)
            self.label = {c: {o: o.replace(",", ";") for o in self.choices[c]} for c in cols}
            self.objective = self.spec.objective
        self.table = {tuple(self.label[c][r[i]] for i, c in enumerate(cols)): float(r[-1]) for r in rows}
        self.f_opt = -max(self.table.values())
        self.dim = len(cols)

    # The starting files of a campaign (used by aobench.agent instead of the BBOB ones).
    def problem_yaml(self) -> str:
        lines = ["name: problem", f"objective: {{name: {self.objective}, direction: maximize}}", "variables:"]
        for c in self.spec.columns:
            opts = ", ".join(json.dumps(o) for o in sorted(self.label[c].values()))
            lines.append(f"  - {{name: {self.var[c]}, type: categorical, choices: [{opts}]}}")
        lines += ["noise: {present: false, replicates_allowed: false}", "candidates: candidates.csv",
                  f"budget: {self.spec.budget}", "parallel: 1", f"seed: {self.seed}"]
        return "\n".join(lines) + "\n"

    def files(self) -> dict[str, str]:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow([self.var[c] for c in self.spec.columns])
        w.writerows(self.table)
        return {"candidates.csv": buf.getvalue()}

    def problem_md(self) -> str:
        n, b = len(self.table), self.spec.budget
        rules = (f"Only the {n} combinations listed in `candidates.csv` can be run; each is run at most once.\n\n"
                 "The outcome is deterministic: the same combination always gives the same value.\n\n"
                 f"Experiments are run one at a time. The budget is {b} experiments, with no earlier data. "
                 f"The result is the highest `{self.objective}` measured.\n")
        if self.blind:
            names = ", ".join(f"`{self.var[c]}` ({len(self.choices[c])} options)" for c in self.spec.columns)
            return (f"# Problem\n\nMaximize `y`, a black-box function of {self.dim} categorical variables: "
                    f"{names}.\n\nThe objective's identity and the meaning of the variables and their options "
                    "are withheld: there is no domain knowledge about it.\n\n" + rules)
        names = "\n".join(f"- `{c}`: {len(self.choices[c])} options" for c in self.spec.columns)
        return (f"# Problem\n\nMaximize the measured product yield (`{self.objective}`, in percent) of a "
                f"reaction by choosing its conditions.\n\n## The reaction (from the dataset's description)\n\n"
                f"{self.description}\n\n## Variables\n\n{names}\n\n"
                "In this screen, \"None\" means no additive (or no aryl halide, a control). Commas in "
                "chemical names (locants such as 1,2,4) are written as semicolons (1;2;4).\n\n## Rules\n\n" + rules)

    def evaluate_row(self, row: dict) -> Evaluation:
        """The measured yield of a data.csv row, as a value to minimize."""
        v = self.table[tuple(row[self.var[c]] for c in self.spec.columns)]
        return Evaluation(-v, -v)

    def shown(self, y: float) -> float:
        """What is written in data.csv for an internal (minimized) value: the yield itself."""
        return -y
