"""What every arm switch of the UCB1 bandit baseline bought: the same analysis as
aobench.decision_auc, for the bandit instead of the agent.

    python -m aobench.bandit_cf list --runs benchmark/runs/main --out benchmark/runs/bandit_cf/decisions.json
    python -m aobench.bandit_cf branch --decisions benchmark/runs/bandit_cf/decisions.json \
        --out benchmark/runs/bandit_cf --workers 8 [--part 0/4]
    python -m aobench.bandit_cf auc --decisions benchmark/runs/bandit_cf/decisions.json \
        --runs benchmark/runs/main --branches benchmark/runs/bandit_cf --csv benchmark/figures/fig3/bandit_auc.csv

A decision is a block the bandit chose by its UCB index that plays a different arm from the block
the bandit chose before it. Its counterfactual is that earlier arm kept on to the end of the budget:
the bandit is run again from the start with the same seed (so it sees the same points and the same
noise draws up to the switch) and from the switch on it plays that arm only, which carries on from
where it was paused. The initialization blocks (one per arm, in a fixed order) are not decisions,
so neither is the first block chosen after them. A decision is dropped when the earlier arm is Sobol
(random search) or had just run out (OptimizerExhausted), which forced the switch.

The bandit's local solvers run in threads and cannot be copied mid-run, hence the rerun. Each branch
checks that its first `after` observations match the original campaign's.

`--solver rldas` does the same for RL-DAS (aobench.baselines.rldas), which plays the same arms in
the same blocks and chooses by its trained policy instead of UCB; after the switch its counterfactual
plays the earlier arm only, as the bandit's does.

AUC is the area under log10 regret above the 1e-8 floor from the switch to the end of the budget, and
the reduction is 1 - AUC_bandit / AUC_counterfactual, as for the agent.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

FLOOR = 1e-8
RANDOM = {"sobol"}


def decisions(runs: Path, solver: str = "bandit") -> list[dict]:
    out = []
    for p in sorted(runs.glob(f"*/{solver}/seed_*.json")):
        task, seed = p.parts[-3], int(p.stem[5:])
        chosen = [b for b in json.loads(p.read_text())["blocks"] if not b["initialization"]]
        for prev, b in zip(chosen, chosen[1:]):
            if b["optimizer"] == prev["optimizer"]:
                continue
            rec = dict(task=task, seed=seed, after=b["after"], block=b["block"], actual=b["optimizer"],
                       cf=prev["optimizer"], solver=solver)
            if prev["optimizer"] in RANDOM:
                rec["drop"] = "random search"
            elif prev.get("exhausted"):
                rec["drop"] = "earlier arm exhausted"
            out.append(rec)
    return out


def path(out: Path, d: dict) -> Path:
    return out / d["task"] / f"seed_{d['seed']}" / f"{d['cf']}_{d['after']}.csv"


def branch(d: dict, runs: Path, out: Path) -> str:
    """Run the bandit again, playing arm d['cf'] only from evaluation d['after'] on."""
    from .baselines import OptimizerExhausted, make_solver
    from .tasks import make_task
    warnings.filterwarnings("ignore", message=".*balance properties.*")
    warnings.filterwarnings("ignore", message=".*not p.d., added jitter.*")
    task = make_task(d["task"], seed=d["seed"])
    budget = task.spec.budget
    solver = d.get("solver", "bandit")
    bandit = make_solver(solver, task.bounds, d["seed"], budget, noisy=task.spec.beta > 0)
    arm = bandit.arm_names.index(d["cf"])
    choose = bandit._select_arm

    def forced():
        if len(bandit.y_) >= d["after"] and not bandit.exhausted[arm]:
            return arm, None
        return choose()
    bandit._select_arm = forced

    with open(runs / d["task"] / solver / f"seed_{d['seed']}.csv", newline="") as f:
        original = [float(r["y"]) for r in csv.DictReader(f)][:d["after"]]
    rows, best_y, regret = [], np.inf, np.inf
    for i in range(budget):
        try:
            X = bandit.ask(1)
        except OptimizerExhausted:
            break
        ev = task.evaluate(X[0])
        if i < len(original) and not np.isclose(ev.y, original[i], rtol=1e-9, atol=0):
            raise RuntimeError(f"evaluation {i + 1} differs from the original campaign "
                               f"({ev.y!r} vs {original[i]!r}): the rerun is not the same campaign")
        bandit.tell(X, [ev.y])
        if ev.y < best_y:
            best_y, regret = ev.y, ev.y_true - task.f_opt
        rows.append((i + 1, ev.y, regret))
    p = path(out, d)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eval", "y", "regret"])
        w.writerows(rows)
    tmp.rename(p)
    return f"{len(rows)} evaluations, final log10 regret {np.log10(max(regret, FLOOR)):.2f}"


def _job(args):
    d, runs, out = args
    t = time.time()
    try:
        return d, branch(d, runs, out), time.time() - t
    except Exception as e:  # noqa: BLE001
        return d, f"FAILED {type(e).__name__}: {e}", time.time() - t


def cost(d: dict) -> float:
    """A rough order for scheduling: GP-BO branches are by far the slowest."""
    from .tasks import SPECS
    rem = SPECS[d["task"]].budget - d["after"]
    return rem * (200 if d["cf"] == "gpbo" else 1) + d["after"]


def run_branches(decs: list[dict], runs: Path, out: Path, workers: int, part: str | None):
    todo = sorted([d for d in decs if "drop" not in d and not path(out, d).exists()], key=cost, reverse=True)
    if part:  # k/n: every n-th branch from the k-th, so each part gets a share of the slow ones
        k, n = map(int, part.split("/"))
        todo = todo[k::n]
    print(f"{len(todo)} branches to run", flush=True)
    env_threads = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    os.environ.update(env_threads)
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_job, (d, runs, out)) for d in todo]
        for f in as_completed(futs):
            d, msg, secs = f.result()
            print(f"{secs:6.0f}s {d['task']} {d['seed']} @{d['after']} keep {d['cf']} (chose {d['actual']}): {msg}",
                  flush=True)


def curve(p: Path, budget: int) -> np.ndarray:
    with open(p, newline="") as f:
        c = np.log10(np.maximum([float(r["regret"]) for r in csv.DictReader(f)], FLOOR))
    return np.concatenate([c, np.full(budget - len(c), c[-1])]) if len(c) < budget else c


def auc_table(decs: list[dict], runs: Path, branches: Path) -> list[dict]:
    from .tasks import SPECS
    rows = []
    for d in decs:
        if "drop" in d:
            continue
        p = path(branches, d)
        if not p.exists():
            print("missing", d["task"], d["seed"], d["after"], file=sys.stderr)
            continue
        b = SPECS[d["task"]].budget
        solver = d.get("solver", "bandit")
        a = curve(runs / d["task"] / solver / f"seed_{d['seed']}.csv", b)
        c = curve(p, b)
        k = d["after"]
        aa, ac = float(np.sum(a[k:] - np.log10(FLOOR))), float(np.sum(c[k:] - np.log10(FLOOR)))
        rows.append(dict(run=solver, task=d["task"], seed=d["seed"], after=k, budget=b, actual=d["actual"],
                         counterfactual=d["cf"], auc_agent=round(aa, 3), auc_cf=round(ac, 3),
                         reduction_pct=round(100 * (1 - aa / ac), 2) if ac > 0 else float("nan"),
                         final_agent=round(a[-1], 3), final_cf=round(c[-1], 3)))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list")
    s.add_argument("--runs", type=Path, default=Path("benchmark/runs/main"))
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--solver", default="bandit", choices=["bandit", "rldas"])
    s = sub.add_parser("branch")
    s.add_argument("--decisions", type=Path, required=True)
    s.add_argument("--runs", type=Path, default=Path("benchmark/runs/main"))
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--part", help="k/n: run only part k of n (for several machines or jobs)")
    s.add_argument("--only", help="task,seed,after: run just this branch, in this process")
    s = sub.add_parser("auc")
    s.add_argument("--decisions", type=Path, required=True)
    s.add_argument("--runs", type=Path, default=Path("benchmark/runs/main"))
    s.add_argument("--branches", type=Path, required=True)
    s.add_argument("--csv", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "list":
        decs = decisions(a.runs, a.solver)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(decs, indent=1))
        kept = [d for d in decs if "drop" not in d]
        print(f"{len(decs)} switches, {len(kept)} with a counterfactual; dropped: "
              + ", ".join(f"{r} {sum(d.get('drop') == r for d in decs)}" for r in sorted({d['drop'] for d in decs if 'drop' in d})))
    elif a.cmd == "branch":
        decs = json.loads(a.decisions.read_text())
        if a.only:
            t, s_, k = a.only.split(",")
            d = next(d for d in decs if d["task"] == t and d["seed"] == int(s_) and d["after"] == int(k))
            print(branch(d, a.runs.resolve(), a.out.resolve()))
        else:
            run_branches(decs, a.runs.resolve(), a.out.resolve(), a.workers, a.part)
    else:
        rows = auc_table(json.loads(a.decisions.read_text()), a.runs, a.branches)
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        x = np.array([r["reduction_pct"] for r in rows])
        x = x[np.isfinite(x)]
        print(f"bandit: n={len(x)} median {np.median(x):.1f}%  positive {np.mean(x > 0):.0%}")


if __name__ == "__main__":
    main()
