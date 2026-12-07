"""Baselines for the ligand libraries (aobench.ligands), run the way the grey-box comparisons are.

A library task is a pool: the choice is *which molecule to assay next*, not a point in a space. So
the solver is given the row indices still available and returns one of them
(`ask_pool(available_indices)`), and its model scores the library's actual rows. The protocol
matches `benchmark/graybox`, whose baselines select candidates directly, and the campaign is the
one those use: `--start` rows drawn at random by the harness and given to the solver, then one row
per step, each told back before the next is asked.

    pool_random   a seeded permutation of the library -- the pure-luck reference
    pool_gp_bo    a GP refit on every observation, scoring every remaining row with LogEI

The continuous solvers in `aobench.baselines` must **not** be used on a library by optimizing over
a box and snapping to the nearest row: uniform points favour rows with empty space around them. On
USP7 that mapping lets a model-free random search find the single best molecule in 20 seeds of 20,
where honest random selection finds it in 0 of 20.

Results go to <out>/<task>/<solver>/seed_<s>.csv as `eval,y,regret`, the layout the agent harness
and `aobench.run` write, so the two can be compared task by task.

    .venv/bin/python -m aobench.ligand_baselines --out benchmark/runs/ligands --tasks usp7 --seeds 5
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .baselines import POOL, OptimizerExhausted, make_pool_solver
from .ligands import LIGANDS, LigandTask


def campaign(task: LigandTask, solver: str, seed: int, start: int, budget: int | None = None) -> list[tuple]:
    """One campaign. Returns (eval, y, regret) per assay, in the task's units (minimized)."""
    budget = budget or task.spec.budget
    rows_x = np.array(task.points, dtype=float)
    values = np.array(task.values, dtype=float)
    opt = make_pool_solver(solver, rows_x, seed=seed, n_init=start)
    rng = np.random.default_rng(seed)
    tested = np.zeros(len(values), dtype=bool)
    out, best = [], np.inf

    def take(i: int):
        nonlocal best
        tested[i] = True
        best = min(best, values[i])
        opt.tell(rows_x[i], [values[i]])
        out.append((len(out) + 1, values[i], best - task.f_opt))

    # The harness draws the initial design and gives it to the solver, as the grey-box runs do.
    for i in rng.choice(len(values), size=min(start, budget), replace=False):
        take(int(i))
    while len(out) < budget:
        available = np.flatnonzero(~tested)
        if not len(available):
            break
        try:
            take(int(opt.ask_pool(available)))
        except OptimizerExhausted:
            break
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m aobench.ligand_baselines", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="*", default=list(LIGANDS), choices=list(LIGANDS))
    p.add_argument("--solvers", nargs="*", default=POOL, choices=POOL)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--budget", type=int, default=None,
                   help="assays per campaign; the task's own budget by default")
    p.add_argument("--start", type=int, default=10,
                   help="rows the harness draws at random before the solver takes over")
    a = p.parse_args(argv)
    for key in a.tasks:
        task = LigandTask(key)
        best_possible = -task.f_opt
        for solver in a.solvers:
            finals = []
            for seed in range(a.seeds):
                tag = solver if a.budget is None else f"{solver}_b{a.budget}"
                path = a.out / key / tag / f"seed_{seed}.csv"
                if not path.exists():
                    rows = campaign(LigandTask(key, seed=seed), solver, seed, a.start, a.budget)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".tmp")
                    with open(tmp, "w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["eval", "y", "regret"])
                        w.writerows(rows)
                    tmp.replace(path)
                with open(path, newline="") as f:
                    finals.append(float(list(csv.DictReader(f))[-1]["regret"]))
            found = best_possible - np.median(finals)
            print(f"{key} {solver}: median best {found:.2f} of {best_possible:.2f} "
                  f"(median regret {np.median(finals):.2f}, {a.seeds} seeds)", flush=True)


if __name__ == "__main__":
    main()
