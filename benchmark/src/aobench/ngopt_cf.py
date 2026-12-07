"""What every switch in NGOpt's plan bought: the same analysis as aobench.bandit_cf and
aobench.hcma_cf, for the switches NGOpt (Nevergrad's default rule-based selector) plans.

    python -m aobench.ngopt_cf list     # rerun each campaign, check it, and note its switches
    python -m aobench.ngopt_cf branch   # each switch's counterfactual
    python -m aobench.ngopt_cf auc      # regret AUC reduction per switch

NGOpt picks its plan from the task's dimension, budget and noise before the run, but the plan can
switch during it (aobench.baselines.shiwa):
- "chain", on the noisy tasks: a portfolio of DiagonalCMA, PSO and DE for half the budget, then a
  noisy (1+1) from everything seen. The counterfactual keeps the portfolio to the end.
- "metamodel", on the noise-free 5-D tasks: CMA-ES until there are enough points for a quadratic
  surrogate, then the surrogate's optimum in place of CMA-ES's point every so often. The switch is
  the surrogate's first use; the counterfactual never uses it (plain CMA-ES from there on).
On unstructured_2d NGOpt picks COBYLA alone, so there is no switch.

A branch is the campaign run again with the same seed and the switch removed: it is the same up to
the switch, which is checked against the original. AUC and its reduction are as in bandit_cf.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .bandit_cf import FLOOR, curve

TASKS = ["ill_conditioned", "ill_conditioned_noisy", "noise_dominated", "plateaus", "few_evals_10d",
         "unstructured_2d"]
ACTUAL = {"chain": "noisy (1+1)", "metamodel": "cma+surrogate"}
CF = {"chain": "portfolio", "metamodel": "cma"}


def campaign(task_name: str, seed: int, keep=None, check: list | None = None, upto: int | None = None):
    """Run NGOpt on one instance; return (rows, switches). Checks the first `upto` values against `check`."""
    from .baselines.shiwa import Shiwa
    from .tasks import make_task
    warnings.filterwarnings("ignore")
    task = make_task(task_name, seed=seed)
    b = task.spec.budget
    opt = Shiwa(task.bounds, seed=seed, budget=b, noisy=task.spec.beta > 0, selector="NGOpt", keep=keep)
    rows, best_y, regret = [], np.inf, np.inf
    n_check = len(check) if check is not None and upto is None else (upto or 0)
    try:
        for i in range(b):
            X = opt.ask(1)
            ev = task.evaluate(X[0])
            if check is not None and i < n_check and ev.y != check[i]:
                raise RuntimeError(f"{task_name} seed {seed}: evaluation {i + 1} differs from the original "
                                   f"campaign ({ev.y!r} vs {check[i]!r})")
            opt.tell(X, [ev.y])
            if ev.y < best_y:
                best_y, regret = ev.y, ev.y_true - task.f_opt
            rows.append((i + 1, ev.y, regret))
    finally:
        opt.close()
    return rows, opt.switches


def pool(workers: int) -> ProcessPoolExecutor:
    """One fresh process per campaign, so that nothing a campaign leaves in a process (numpy's global
    generator, a Nevergrad thread) can reach the next."""
    return ProcessPoolExecutor(workers, mp_context=get_context("spawn"), max_tasks_per_child=1)


def original(runs: Path, task: str, seed: int) -> list[float]:
    with open(runs / task / "ngopt" / f"seed_{seed}.csv", newline="") as f:
        return [float(r["y"]) for r in csv.DictReader(f)]


def _list_one(args):
    runs, t, s = args
    _, switches = campaign(t, s, check=original(runs, t, s))
    return [dict(task=t, seed=s, after=sw["after"], kind=sw["kind"], actual=ACTUAL[sw["kind"]], cf=CF[sw["kind"]])
            for sw in switches]


def path(out: Path, d: dict) -> Path:
    return out / d["task"] / f"seed_{d['seed']}" / f"{d['kind']}_{d['after']}.csv"


def _branch(args):
    d, runs, out = args
    t0 = time.time()
    try:
        rows, _ = campaign(d["task"], d["seed"], keep=d["kind"], check=original(runs, d["task"], d["seed"]),
                           upto=d["after"])
        p = path(out, d)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["eval", "y", "regret"])
            w.writerows(rows)
        return d, f"final log10 regret {np.log10(max(rows[-1][2], FLOOR)):.2f}", time.time() - t0
    except Exception as e:  # noqa: BLE001
        return d, f"FAILED {type(e).__name__}: {e}", time.time() - t0


def auc_table(decs: list[dict], runs: Path, branches: Path) -> list[dict]:
    from .tasks import SPECS
    rows = []
    for d in decs:
        p = path(branches, d)
        if not p.exists():
            continue
        b = SPECS[d["task"]].budget
        a, c = curve(runs / d["task"] / "ngopt" / f"seed_{d['seed']}.csv", b), curve(p, b)
        k = d["after"]
        aa, ac = float(np.sum(a[k:] - np.log10(FLOOR))), float(np.sum(c[k:] - np.log10(FLOOR)))
        rows.append(dict(run="ngopt", task=d["task"], seed=d["seed"], after=k, budget=b, actual=d["actual"],
                         counterfactual=d["cf"], kind=d["kind"], auc_agent=round(aa, 3), auc_cf=round(ac, 3),
                         reduction_pct=round(100 * (1 - aa / ac), 2) if ac > 0 else float("nan"),
                         final_agent=round(a[-1], 3), final_cf=round(c[-1], 3)))
    return rows


def main(argv=None):
    root = Path("benchmark/runs")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=["list", "branch", "auc"])
    p.add_argument("--runs", type=Path, default=root / "main")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--decisions", type=Path, default=root / "ngopt_cf" / "decisions.json")
    p.add_argument("--branches", type=Path, default=root / "ngopt_cf")
    p.add_argument("--csv", type=Path, default=root / "ngopt_cf" / "ngopt_auc.csv")
    a = p.parse_args(argv)
    os.environ.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    runs = a.runs.resolve()
    if a.cmd == "list":
        jobs = [(runs, t, s) for t in TASKS for s in range(a.seeds)]
        with pool(a.workers) as ex:
            decs = [d for r in ex.map(_list_one, jobs) for d in r]
        a.decisions.parent.mkdir(parents=True, exist_ok=True)
        a.decisions.write_text(json.dumps(decs, indent=1))
        print(f"{len(decs)} switches: " + ", ".join(f"{k} {sum(d['kind'] == k for d in decs)}" for k in ACTUAL))
    elif a.cmd == "branch":
        decs = [d for d in json.loads(a.decisions.read_text()) if not path(a.branches, d).exists()]
        print(f"{len(decs)} branches to run", flush=True)
        with pool(a.workers) as ex:
            for f in as_completed([ex.submit(_branch, (d, runs, a.branches.resolve())) for d in decs]):
                d, msg, secs = f.result()
                print(f"{secs:5.0f}s {d['task']} {d['seed']} @{d['after']} keep {d['cf']}: {msg}", flush=True)
    else:
        rows = auc_table(json.loads(a.decisions.read_text()), runs, a.branches.resolve())
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for k in (None, *ACTUAL):
            v = np.array([r["reduction_pct"] for r in rows if k is None or r["kind"] == k])
            v = v[np.isfinite(v)]
            if len(v):
                print(f"{k or 'all':9s} n={len(v):3d} median {np.median(v):6.1f}%  helped {np.mean(v > 0):.0%}")


if __name__ == "__main__":
    main()
