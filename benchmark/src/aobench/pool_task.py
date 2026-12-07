"""A grey-box pool task (benchmark/graybox) as a continuous task, for solvers that propose points.

The pools are finite tables of candidates (features, label) from the cheapest_lunch repository,
which is not part of this one: set AOBENCH_POOL_DATA to its data/ folder (default: a checkout next
to this repository). Each feature is min-max scaled over the pool to [-5, 5] (a constant one to 0),
and a point maps to the nearest candidate not yet tested in the campaign (Euclidean, ties to the
lowest row), as cheapest_lunch's own pool tasks do. So a campaign never tests a candidate twice.
The objective is minimized: -y for a maximized label. Regret is in the label's units.

Used by aobench.hcma_orig as task "pool_<name>", e.g. pool_sup.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("AOBENCH_POOL_DATA",
                           Path(__file__).resolve().parents[4] / "cheapest_lunch_upstream" / "data"))
# name: (maximize, budget), from benchmark/graybox/TASKS.md
POOLS = {"sup": (True, 250), "mix_1": (False, 250), "rct_1": (True, 250), "mat_1": (True, 250),
         "mat_2": (True, 250), "mat_5": (True, 100), "mat_6": (True, 100)}


@dataclass
class Spec:
    budget: int


@dataclass
class Evaluation:
    y: float
    y_true: float


class PoolTask:
    def __init__(self, name: str, seed: int = 0):
        maximize, budget = POOLS[name]
        with open(DATA / name / "main.csv", newline="", encoding="utf-8-sig") as f:
            r = csv.reader(f)
            head = next(r)
            rows = [list(map(float, row[1:])) for row in r]
        a = np.array(rows)
        X, y = a[:, :-1], a[:, -1]
        lo, span = X.min(0), np.ptp(X, axis=0)
        self.points = np.where(span > 0, -5 + 10 * (X - lo) / np.where(span > 0, span, 1), 0.0)
        self.values = -y if maximize else y
        self.name, self.seed, self.dim = name, seed, X.shape[1]
        self.spec = Spec(budget)
        self.f_opt = float(self.values.min())
        self.tested = np.zeros(len(y), dtype=bool)
        self.order: list[int] = []  # rows tested, in order

    def evaluate(self, x) -> Evaluation:
        d = ((self.points - np.asarray(x, dtype=float)) ** 2).sum(1)
        d[self.tested] = np.inf
        i = int(np.argmin(d))
        self.tested[i] = True
        self.order.append(i)
        v = float(self.values[i])
        return Evaluation(v, v)
