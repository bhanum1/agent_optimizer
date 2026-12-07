"""The authors' own HCMA (Loshchilov, Schoenauer and Sebag, GECCO 2013 BBOB workshop), their MATLAB
code run on our tasks, beside our Python reimplementation (aobench.baselines.hcma).

    python -m aobench.hcma_orig fetch                # download, unpack and compile it (needs MATLAB)
    python -m aobench.hcma_orig run --workers 6      # as on BBOB: may leave the box   -> hcma_orig
    python -m aobench.hcma_orig run --box --workers 6  # kept in [-5, 5]^d, as our solvers -> hcma_box
    python -m aobench.hcma_orig list                 # hcma_box's switches, from its logs
    python -m aobench.hcma_orig branch --workers 6   # each switch's counterfactual, rerun in MATLAB
    python -m aobench.hcma_orig auc                  # regret AUC reduction per switch, as aobench.bandit_cf
    python -m aobench.hcma_orig run --box --tasks pool_sup --seeds 0 --runs benchmark/runs/graybox_hcma
                                                     # a grey-box pool (aobench.pool_task)

`fetch` downloads HCMA_ToReproduce.tgz from the authors' BBOB 2013 code folder (linked from
sites.google.com/site/bbobgecco2013) into benchmark/third_party/hcma2013 (ignored by git: the code
has no licence, so it is not committed) and compiles its C++ MEX files: NEWUOA and the ranking SVM.

Their code is unchanged; only BBOB's fgeneric.m, through which it sees the function, is replaced
by ours (benchmark/src/aobench/hcma_matlab/fgeneric.m), and their driver (Adapter.m with exp1.m's
settings, the runs submitted to BBOB 2013) by run_hcma.m, the same loop for one task and seed:
NEWUOA for 10 n evaluations, then BIPOP-saACM-ES-k with STEP, restarted until the budget is spent.
The surrogate is theirs: a ranking SVM with self-adapted hyperparameters. As in BBOB's fgeneric,
the run stops once the best noise-free value is within 1e-8 of f_opt (our regret floor, so nothing
is lost; the curve is held at its last value). Each evaluation comes from Python, through MATLAB's
Python interface, so the noise and instances are the other solvers'. Their CMA-ES seeds itself
from the clock at every restart; hcma_matlab/clock.m stands in for MATLAB's, fixed by the seed, so
a campaign can be run again with the same result.

Two versions, which differ only in the box:
- hcma_orig, as on BBOB, which has no box: points outside [-5, 5]^d are evaluated there, and the
  code relies on that (NEWUOA starts with radius 10, CMA-ES with sigma 2 from [-4, 4]^d); 10-40% of
  its evaluations are outside. Clipping them (AOBENCH_HCMA_CLIP=1) breaks its models: on
  ill_conditioned the final log10 regret is about 2 instead of -8.
- hcma_box, kept in the box as our other solvers are, each part by its own means:
  - NEWUOA is replaced by BOBYQA, Powell's version of it for bounds (Py-BOBYQA, as in our
    reimplementation), with the same settings (2n + 1 points, 10 n evaluations, restarted from a
    uniform point in [-4, 4]^d) and the largest starting radius the box allows, 5 (the paper's is 10).
  - CMA-ES gets the bounds through its own options (LBounds, UBounds = -5, 5): Hansen's boundary
    handling, which evaluates the point repaired into the box and ranks it with an adaptive
    quadratic penalty for its distance from the sampled one. The surrogate learns from the repaired
    points. This needs one line in xacmes.m, so `fetch` writes a copy, xacmes_box.m, with it.
  - STEP already searches [-5, 5] on every coordinate.
  Any point still outside is clipped and counted in the campaign's log: a handful in a whole run,
  outside by about 1e-15 (rounding).
Results go to <runs>/<task>/<hcma_orig or hcma_box>/seed_<s>.csv, as the other baselines'.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "benchmark" / "third_party" / "hcma2013"
OURS = Path(__file__).resolve().parent / "hcma_matlab"
MATLAB = os.environ.get("MATLAB", "/Applications/MATLAB_R2025b.app/bin/matlab")
URL = "https://drive.usercontent.google.com/download?id=1ICfdGEhCBMPy4tm0e-91zIyOsLWdQd-b&export=download&confirm=t"
MEX = ["newuoa.cpp", "RankSVMLearn.cpp", "RankSVMFunc.cpp", "EstimError.cpp"]
CLIP = os.environ.get("AOBENCH_HCMA_CLIP", "0") == "1"  # read in the MATLAB process
TASKS = ["ill_conditioned", "ill_conditioned_noisy", "noise_dominated", "plateaus", "few_evals_10d",
         "unstructured_2d"]
# The one line hcma_box adds to xacmes.m: CMA-ES's own bound handling.
BOX_ANCHOR = "\nopts.DispFinal = 'off';"  # at the start of a line (hyper_opts.DispFinal is another)
BOX_LINE = "opts.LBounds = -5; opts.UBounds = 5;  % aobench: the box, as our other solvers have it"
# Their two rules that stop STEP; each `useSTEP = 0;` becomes a call to hcma_matlab/aob_step_stop.m.
STEP_STOPS = [
    ("if (best > STEPalgo.curbest + STEPalgo.precision)\r\n                     useSTEP = 0;",
     "if (best > STEPalgo.curbest + STEPalgo.precision)\r\n                     useSTEP = aob_step_stop({rule});"),
    ("(best > oldbest + STEPalgo.precision))\r\n                    useSTEP = 0;",
     "(best > oldbest + STEPalgo.precision))\r\n                    useSTEP = aob_step_stop({rule});"),
]


class Bridge:
    """One campaign, called from MATLAB: evaluates points and keeps the rows."""

    def __init__(self, task: str, seed: int, box: bool = False):
        task = str(task)
        if task.startswith("pool_"):  # a grey-box pool, aobench.pool_task
            from .pool_task import PoolTask
            self.task = PoolTask(task[len("pool_"):], seed=int(seed))
        else:
            from .tasks import make_task
            self.task = make_task(task, seed=int(seed))
        self.budget, self.f_opt = int(self.task.spec.budget), float(self.task.f_opt)
        self.box = bool(box)
        self.rows, self._best_y, self._regret = [], np.inf, np.inf
        self.fbest_true = np.inf
        self.outside = 0  # evaluations requested outside [-5, 5]^d
        self.excess = 0.0  # the farthest of them from the box

    def evaluate(self, x):
        if len(self.rows) >= self.budget:
            raise RuntimeError("budget spent")
        u = np.asarray(x, dtype=float).ravel()
        out = bool(np.any(np.abs(u) > 5.0))
        self.outside += out
        self.excess = max(self.excess, float(np.max(np.abs(u))) - 5.0)
        if CLIP or (self.box and out):
            u = np.clip(u, -5.0, 5.0)
        ev = self.task.evaluate(u)
        if ev.y < self._best_y:
            self._best_y, self._regret = ev.y, ev.y_true - self.f_opt
        self.fbest_true = min(self.fbest_true, ev.y_true)
        self.rows.append((len(self.rows) + 1, ev.y, self._regret))
        return ev.y, ev.y_true

    def bobyqa(self, x0, maxfun: int) -> int:
        """hcma_box's NEWUOA phase: BOBYQA in the box from x0 for at most maxfun evaluations; returns
        how many it used. Settings as their NEWUOA's: 2n + 1 points, rhoend 1e-16; rhobeg 5."""
        import pybobyqa
        n0, d = len(self.rows), self.task.dim
        x0 = np.asarray(x0, dtype=float).ravel()
        lo, hi = np.full(d, -5.0), np.full(d, 5.0)
        pybobyqa.solve(lambda x: self.evaluate(x)[0], x0, bounds=(lo, hi), npt=2 * d + 1, rhobeg=5.0,
                       rhoend=1e-16, maxfun=int(maxfun), do_logging=False, seek_global_minimum=False)
        return len(self.rows) - n0

    def save(self, path: str):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["eval", "y", "regret"])
            w.writerows(pad(self.rows, self.budget))


def pad(rows: list, budget: int) -> list:
    """Rows to the full budget: a run that stopped at the target holds its best value and regret."""
    rows = list(rows)
    best = min(r[1] for r in rows)
    return rows + [(i + 1, best, rows[-1][2]) for i in range(len(rows), budget)]


def fetch():
    src = CODE / "src"
    if src.exists():
        shutil.rmtree(src)
    src.mkdir(parents=True)
    tgz = CODE / "HCMA_ToReproduce.tgz"
    urllib.request.urlretrieve(URL, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(src, filter="data")
    code = src / "hybridCMA"
    (code / "fgeneric.m").unlink()  # BBOB's; ours (hcma_matlab/) takes its place
    write_box(code)
    cmd = "; ".join(f"mex -silent {m}" for m in MEX)
    with open(CODE / "compile.log", "w") as f:  # a file, not a pipe: MATLAB's service host keeps pipes open
        subprocess.run([MATLAB, "-batch", f"cd('{code}'); {cmd}"], check=True, stdout=f, stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL)
    print(f"compiled in {code}:", sorted(p.name for p in code.glob(f"*.{mexext()}")))


def write_box(code: Path):
    """xacmes_box.m: their xacmes.m with CMA-ES's bounds set, and a hook where STEP is stopped."""
    with open(code / "xacmes.m", newline="", errors="replace") as f:  # keep its CRLF line ends
        s = f.read()
    assert s.count(BOX_ANCHOR) == 1 and s.startswith("function [xbest] = xacmes(")
    s = s.replace("function [xbest] = xacmes(", "function [xbest] = xacmes_box(", 1)
    s = s.replace(BOX_ANCHOR, BOX_ANCHOR + "\n" + BOX_LINE, 1)
    # Where STEP is stopped, a hook that logs the switch (and in a counterfactual keeps STEP on).
    for rule, (old, new) in enumerate(STEP_STOPS, 1):
        assert s.count(old) == 1, old
        s = s.replace(old, new.format(rule=rule), 1)
    with open(code / "xacmes_box.m", "w", newline="") as f:
        f.write(s)


def mexext() -> str:
    return {"darwin": "mexmaca64" if os.uname().machine == "arm64" else "mexmaci64"}.get(sys.platform, "mexa64")


def matlab(task: str, seed: int, p: Path, box: bool, keep: str = "", after: int = 0) -> str:
    """Run one campaign in MATLAB, writing its rows to p and its output to p's .log; '' or an error."""
    code = CODE / "src" / "hybridCMA"
    if box and not (code / "xacmes_box.m").exists():
        write_box(code)
    paths = [str(ROOT / "benchmark" / "src")] + [s for s in sys.path if s.endswith("site-packages")]
    pylist = "{" + ",".join(f"'{s}'" for s in paths) + "}"
    cmd = (f"addpath('{code}'); addpath('{OURS}'); cd('{OURS}'); "
           f"run_hcma('{task}', {seed}, '{p}', '{sys.executable}', {pylist}, {int(box)}, '{keep}', {after});")
    log = p.with_suffix(".log")  # a file, not a pipe: MATLAB's service host keeps pipes open
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        r = subprocess.run([MATLAB, "-batch", cmd], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if r.returncode or not p.exists():
        return f"FAILED, see {log}\n{log.read_text()[-1500:]}"
    return ""


def final(p: Path) -> str:
    with open(p, newline="") as f:
        last = list(csv.DictReader(f))[-1]
    return f"final log10 regret {np.log10(max(float(last['regret']), 1e-8)):.2f}"


def run_one(task: str, seed: int, out: Path, box: bool) -> str:
    p = out / task / ("hcma_box" if box else "hcma_orig") / f"seed_{seed}.csv"
    if p.exists():
        return f"{task} {seed}: exists"
    err = matlab(task, seed, p, box)
    if err:
        return f"{task} {seed}: {err}"
    return f"{task} {seed}: {final(p)}; {p.with_suffix('.log').read_text().strip().splitlines()[-1]}"


# --- Decision counterfactuals, as aobench.hcma_cf for our reimplementation ---------------------
# hcma_box switches by fixed rules: "newuoa", leaving BOBYQA for CMA-ES and STEP after 10 n
# evaluations (BOBYQA restarted until then, so this is always the rule's choice); and "step", each
# time a rule stops STEP (once per xacmes run, so it can happen more than once in a campaign). The
# counterfactual keeps the method switched away from to the end of the budget: BOBYQA restarted
# from uniform points, or STEP never stopped from that switch on. A branch is the campaign run again
# with the same seed, which replays it exactly up to the switch (checked).

def decisions(runs: Path, tasks=TASKS, seeds=range(10)) -> list[dict]:
    out = []
    for t in tasks:
        for s in seeds:
            log = (runs / t / "hcma_box" / f"seed_{s}.log").read_text()
            for line in log.splitlines():
                w = line.split()
                if len(w) >= 3 and w[0] == "switch":
                    out.append(dict(task=t, seed=s, after=int(w[2]), kind=w[1],
                                    actual={"newuoa": "cma+step", "step": "cma"}[w[1]],
                                    cf={"newuoa": "newuoa", "step": "cma+step"}[w[1]]))
    return out


def branch_path(out: Path, d: dict) -> Path:
    return out / d["task"] / f"seed_{d['seed']}" / f"{d['kind']}_{d['after']}.csv"


def ys(p: Path) -> list[float]:
    with open(p, newline="") as f:
        return [float(r["y"]) for r in csv.DictReader(f)]


def branch_one(d: dict, runs: Path, out: Path) -> str:
    p = branch_path(out, d)
    tag = f"{d['task']} {d['seed']} @{d['after']} keep {d['cf']}"
    if p.exists():
        return f"{tag}: exists"
    err = matlab(d["task"], d["seed"], p, True, keep=d["kind"], after=d["after"])
    if err:
        return f"{tag}: {err}"
    a, b = ys(runs / d["task"] / "hcma_box" / f"seed_{d['seed']}.csv")[:d["after"]], ys(p)[:d["after"]]
    if a != b:
        k = next(i for i, (u, v) in enumerate(zip(a, b)) if u != v)
        p.rename(p.with_suffix(".mismatch.csv"))
        return f"{tag}: FAILED, differs from the campaign at evaluation {k + 1}"
    return f"{tag}: {final(p)}"


def auc_rows(decs: list[dict], runs: Path, branches: Path) -> list[dict]:
    from .bandit_cf import FLOOR, curve
    from .tasks import SPECS
    rows = []
    for d in decs:
        p = branch_path(branches, d)
        if not p.exists():
            continue
        b = SPECS[d["task"]].budget
        a, c = curve(runs / d["task"] / "hcma_box" / f"seed_{d['seed']}.csv", b), curve(p, b)
        k = d["after"]
        aa, ac = float(np.sum(a[k:] - np.log10(FLOOR))), float(np.sum(c[k:] - np.log10(FLOOR)))
        rows.append(dict(run="hcma_box", task=d["task"], seed=d["seed"], after=k, budget=b, actual=d["actual"],
                         counterfactual=d["cf"], kind=d["kind"], auc_agent=round(aa, 3), auc_cf=round(ac, 3),
                         reduction_pct=round(100 * (1 - aa / ac), 2) if ac > 0 else float("nan"),
                         final_agent=round(a[-1], 3), final_cf=round(c[-1], 3)))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    r = sub.add_parser("run")
    r.add_argument("--runs", type=Path, default=ROOT / "benchmark" / "runs" / "main")
    r.add_argument("--tasks", nargs="+", default=TASKS)
    r.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--box", action="store_true", help="keep every evaluation in the box (hcma_box)")
    for name in ("list", "branch", "auc"):
        c = sub.add_parser(name, help="decision counterfactuals of hcma_box")
        c.add_argument("--runs", type=Path, default=ROOT / "benchmark" / "runs" / "main")
        c.add_argument("--decisions", type=Path, default=ROOT / "benchmark" / "runs" / "hcma_box_cf" / "decisions.json")
        c.add_argument("--branches", type=Path, default=ROOT / "benchmark" / "runs" / "hcma_box_cf")
        c.add_argument("--workers", type=int, default=6)
        c.add_argument("--csv", type=Path, default=ROOT / "benchmark" / "runs" / "hcma_box_cf" / "hcma_box_auc.csv")
    a = p.parse_args(argv)
    if a.cmd == "fetch":
        fetch()
        return
    if a.cmd == "list":
        decs = decisions(a.runs.resolve())
        a.decisions.parent.mkdir(parents=True, exist_ok=True)
        a.decisions.write_text(json.dumps(decs, indent=1))
        print(f"{len(decs)} switches: {sum(d['kind'] == 'newuoa' for d in decs)} newuoa, "
              f"{sum(d['kind'] == 'step' for d in decs)} step")
        return
    if a.cmd == "branch":
        decs = json.loads(a.decisions.read_text())
        with ThreadPoolExecutor(a.workers) as ex:
            for msg in ex.map(lambda d: branch_one(d, a.runs.resolve(), a.branches.resolve()), decs):
                print(msg, flush=True)
        return
    if a.cmd == "auc":
        rows = auc_rows(json.loads(a.decisions.read_text()), a.runs.resolve(), a.branches.resolve())
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for k in (None, "newuoa", "step"):
            v = np.array([r["reduction_pct"] for r in rows if k is None or r["kind"] == k])
            v = v[np.isfinite(v)]
            print(f"{k or 'all':6s} n={len(v)} median {np.median(v):.1f}%  helped {np.mean(v > 0):.0%}")
        return
    jobs = [(t, s) for t in a.tasks for s in a.seeds]
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(lambda j: run_one(j[0], j[1], a.runs.resolve(), a.box), jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
