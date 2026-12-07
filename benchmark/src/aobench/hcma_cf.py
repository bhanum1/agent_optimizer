"""What every rule-based switch of the HCMA baseline bought: the same analysis as aobench.bandit_cf,
for HCMA's two switches instead of the bandit's arm changes.

    python -m aobench.hcma_cf list --runs benchmark/runs/main --out benchmark/runs/hcma_cf/decisions.json
    python -m aobench.hcma_cf branch --decisions benchmark/runs/hcma_cf/decisions.json \
        --out benchmark/runs/hcma_cf --workers 8
    python -m aobench.hcma_cf auc --decisions benchmark/runs/hcma_cf/decisions.json \
        --runs benchmark/runs/main --branches benchmark/runs/hcma_cf --csv benchmark/runs/hcma_cf/hcma_auc.csv

HCMA switches by fixed rules, at most twice in a campaign:
- "newuoa": after 10 n evaluations it leaves NEWUOA (BOBYQA) for CMA-ES with STEP beside it. The
  counterfactual keeps BOBYQA on to the end of the budget, restarted from a uniform random point
  whenever it stops. Dropped when BOBYQA had stopped by itself before 10 n (no choice was made).
- "step": the rule that stops STEP (worse than CMA-ES, or its combined point got worse). The
  counterfactual never stops STEP, so it keeps half of the evaluations beside CMA-ES.

Each branch is HCMA run again from the start with the same seed and the switch's rule changed: it
sees the same points and noise draws up to the switch, which is checked against the original
campaign. The decisions are found the same way, by running each campaign again and checking it
matches the saved one. AUC and its reduction are as in aobench.bandit_cf.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .bandit_cf import FLOOR, curve

TASKS = ["ill_conditioned", "ill_conditioned_noisy", "noise_dominated", "plateaus", "few_evals_10d",
         "unstructured_2d"]


def campaign(task_name: str, seed: int, keep=None, check: list | None = None, upto: int | None = None):
    """Run HCMA on one instance; return (rows, switches). Checks the first `upto` values against `check`."""
    from .baselines.hcma import HCMA
    from .tasks import make_task
    warnings.filterwarnings("ignore")
    task = make_task(task_name, seed=seed)
    opt = HCMA(task.bounds, seed=seed, keep=keep)
    rows, best_y, regret = [], np.inf, np.inf
    n_check = len(check) if upto is None else upto
    for i in range(task.spec.budget):
        X = opt.ask(1)
        ev = task.evaluate(X[0])
        if check is not None and i < n_check and not np.isclose(ev.y, check[i], rtol=1e-9, atol=0):
            raise RuntimeError(f"{task_name} seed {seed}: evaluation {i + 1} differs from the original "
                               f"campaign ({ev.y!r} vs {check[i]!r})")
        opt.tell(X, [ev.y])
        if ev.y < best_y:
            best_y, regret = ev.y, ev.y_true - task.f_opt
        rows.append((i + 1, ev.y, regret))
    return rows, opt.switches


def original(runs: Path, task: str, seed: int) -> list[float]:
    with open(runs / task / "hcma" / f"seed_{seed}.csv", newline="") as f:
        return [float(r["y"]) for r in csv.DictReader(f)]


def _list_one(args):
    runs, t, s = args
    _, switches = campaign(t, s, check=original(runs, t, s))
    out = []
    for sw in switches:
        rec = dict(task=t, seed=s, after=sw["after"], kind=sw["kind"],
                   actual={"newuoa": "cma+step", "step": "cma"}[sw["kind"]],
                   cf={"newuoa": "newuoa", "step": "cma+step"}[sw["kind"]])
        if sw["forced"]:
            rec["drop"] = "newuoa stopped by itself"
        out.append(rec)
    return out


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
        if "drop" in d or not p.exists():
            continue
        b = SPECS[d["task"]].budget
        a = curve(runs / d["task"] / "hcma" / f"seed_{d['seed']}.csv", b)
        c = curve(p, b)
        k = d["after"]
        aa, ac = float(np.sum(a[k:] - np.log10(FLOOR))), float(np.sum(c[k:] - np.log10(FLOOR)))
        rows.append(dict(run="hcma", task=d["task"], seed=d["seed"], after=k, budget=b, actual=d["actual"],
                         counterfactual=d["cf"], kind=d["kind"], auc_agent=round(aa, 3), auc_cf=round(ac, 3),
                         reduction_pct=round(100 * (1 - aa / ac), 2) if ac > 0 else float("nan"),
                         final_agent=round(a[-1], 3), final_cf=round(c[-1], 3)))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("list", "branch", "auc"):
        s = sub.add_parser(name)
        s.add_argument("--runs", type=Path, default=Path("benchmark/runs/main"))
        s.add_argument("--workers", type=int, default=8)
        if name == "list":
            s.add_argument("--seeds", type=int, default=10)
            s.add_argument("--out", type=Path, required=True)
        else:
            s.add_argument("--decisions", type=Path, required=True)
        if name == "branch":
            s.add_argument("--out", type=Path, required=True)
        if name == "auc":
            s.add_argument("--branches", type=Path, required=True)
            s.add_argument("--csv", type=Path, required=True)
    a = p.parse_args(argv)
    os.environ.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    runs = a.runs.resolve()
    if a.cmd == "list":
        jobs = [(runs, t, s) for t in TASKS for s in range(a.seeds)]
        with ProcessPoolExecutor(a.workers) as ex:
            decs = [d for r in ex.map(_list_one, jobs) for d in r]
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(decs, indent=1))
        kept = [d for d in decs if "drop" not in d]
        print(f"{len(decs)} switches, {len(kept)} with a counterfactual "
              f"({sum(d['kind'] == 'newuoa' for d in kept)} newuoa, {sum(d['kind'] == 'step' for d in kept)} step)")
    elif a.cmd == "branch":
        decs = [d for d in json.loads(a.decisions.read_text()) if "drop" not in d and not path(a.out, d).exists()]
        print(f"{len(decs)} branches to run", flush=True)
        with ProcessPoolExecutor(a.workers) as ex:
            for f in as_completed([ex.submit(_branch, (d, runs, a.out.resolve())) for d in decs]):
                d, msg, secs = f.result()
                print(f"{secs:5.0f}s {d['task']} {d['seed']} @{d['after']} keep {d['cf']}: {msg}", flush=True)
    else:
        rows = auc_table(json.loads(a.decisions.read_text()), a.runs, a.branches)
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        x = np.array([r["reduction_pct"] for r in rows])
        x = x[np.isfinite(x)]
        print(f"hcma: n={len(x)} median {np.median(x):.1f}%  positive {np.mean(x > 0):.0%}")
        for k in ("newuoa", "step"):
            v = np.array([r["reduction_pct"] for r in rows if r["kind"] == k])
            v = v[np.isfinite(v)]
            if len(v):
                print(f"  {k:6s} n={len(v)} median {np.median(v):.1f}%  positive {np.mean(v > 0):.0%}")


if __name__ == "__main__":
    main()
