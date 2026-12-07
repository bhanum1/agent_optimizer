"""What every key decision bought, over all campaigns: the area under its regret curve against
its counterfactual's.

  python -m aobench.decision_auc list --runs benchmark/runs/opus_high benchmark/runs/sonnet_medium \
      --out benchmark/runs/counterfactual_all/decisions.json
  python -m aobench.decision_auc branch --decisions benchmark/runs/counterfactual_all/decisions.json \
      --out benchmark/runs/counterfactual_all --workers 8
  python -m aobench.decision_auc auc --decisions benchmark/runs/counterfactual_all/decisions.json \
      --branches benchmark/runs/counterfactual_all --csv benchmark/figures/fig3/decision_auc.csv

A decision is a block that does not carry the previous block on: a new optimizer, a list of points
the agent worked out itself, or the same script restarted. Its counterfactual is the optimizer the
agent was running at that point -- the latest earlier block that ran a script, not a list of
points -- carried on to the end of the budget (aobench.counterfactual): continued from its saved
state where the state saved then still exists, otherwise restarted on the same data. A decision is
dropped when there is no earlier optimizer (only listed points before it) or when that optimizer
is random search (a Sobol design), since carrying on random search is not a counterfactual anyone
would run.

AUC is the area under log10 regret above the 1e-8 floor, from the decision to the end of the
budget (before it the two curves are the same). The reduction is 1 - AUC_agent / AUC_counterfactual:
positive when the decision lowered the curve, 100% when it reached the floor at once.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

RANDOM = {"sobol.py"}  # scripts that are random search: their counterfactuals are dropped
FLOOR = 1e-8


def project(runs: Path, task: str, seed: int) -> Path:
    rec = Path((runs / task / "agent" / f"seed_{seed}" / "workspace.txt").read_text().strip())
    return (rec if rec.is_dir() else runs / "workspaces" / rec.name) / ".agentoptimizer"


def decisions(runs: Path) -> list[dict]:
    out = []
    for t in sorted(p.name for p in runs.iterdir() if (p / "agent").is_dir()):
        for s in sorted((runs / t / "agent").glob("seed_*.csv")):
            seed = int(s.stem[5:])
            proj = project(runs, t, seed)
            blocks = [json.loads(b.read_text()) for b in sorted((proj / "blocks").glob("*.json"))]
            for k, b in enumerate(blocks[1:], 1):
                if b["label"] == blocks[k - 1]["label"] and b.get("state") == "continue":
                    continue  # carried on: not a decision
                rec = dict(run=runs.name, task=t, seed=seed, after=b["after"], block=b["block"],
                           actual=b["label"])
                cf = next((p for p in reversed(blocks[:k]) if p["script"] != "points"), None)
                if cf is None:
                    out.append({**rec, "drop": "no earlier optimizer"})
                    continue
                if cf["label"] == b["label"] and b.get("state") == "continue":
                    continue  # back to the optimizer it was running, after a few listed points
                if Path(cf["script"]).name in RANDOM:
                    out.append({**rec, "cf": cf["label"], "drop": "random search"})
                    continue
                st = proj / "state" / f"{cf['label']}.json"
                saved = json.loads(st.read_text()) if st.exists() else {}
                # Continue only from a state saved before this decision; an optimizer that had
                # finished (saved: false) has nothing to continue, so it is restarted.
                cont = (st.with_suffix(".state").exists() and "source_file" in saved
                        and saved.get("block", 0) < b["block"])
                prop = {"script": cf["script"], "label": cf["label"] if cont else f"cf_{cf['label']}",
                        "args": cf.get("args", {}), "state": "continue" if cont else "restart"}
                out.append({**rec, "cf": cf["label"], "mode": prop["state"], "proposal": prop})
    return out


def folder(out: Path, d: dict) -> Path:
    return out / d["run"] / d["task"] / f"seed_{d['seed']}" / f"{d['proposal']['label']}_{d['after']}" / "r0"


def run_branches(decs: list[dict], runs_root: Path, out: Path, workers: int, timeout: int):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def go(d):
        if (folder(out, d) / "result.csv").exists():
            return
        log = out / "logs" / f"{d['run']}_{d['task']}_{d['seed']}_{d['after']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        try:
            r = subprocess.run([sys.executable, "-m", "aobench.counterfactual", "--runs", str(runs_root / d["run"]),
                                "--task", d["task"], "--seed", str(d["seed"]), "--after", str(d["after"]),
                                "--proposal", json.dumps(d["proposal"]), "--out", str(out / d["run"])],
                               stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, timeout=timeout)
            st = "ok" if r.returncode == 0 else f"fail{r.returncode}"
        except subprocess.TimeoutExpired:
            st = "timeout"
        print(f"{st} {time.time() - t:.0f}s {d['run']} {d['task']} {d['seed']} {d['after']}", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(go, [d for d in decs if "proposal" in d]))


def curve(path: Path, task) -> np.ndarray:
    """log10 true regret of the best measured point after each evaluation (as in Figure 3)."""
    from .fig3 import curve as c
    x = c(path, task)
    b = task.spec.budget
    return np.concatenate([x, np.full(b - len(x), x[-1])]) if len(x) < b else x


def auc(c: np.ndarray, after: int) -> float:
    return float(np.sum(c[after:] - np.log10(FLOOR)))


def auc_table(decs: list[dict], runs_root: Path, branches: Path) -> list[dict]:
    from .tasks import make_task
    rows, agents = [], {}
    for d in decs:
        if "proposal" not in d:
            continue
        p = folder(branches, d) / "workspace" / ".agentoptimizer" / "data.csv"
        if not (folder(branches, d) / "result.csv").exists():
            print("missing", d["run"], d["task"], d["seed"], d["after"], file=sys.stderr)
            continue
        task = make_task(d["task"], d["seed"])
        key = (d["run"], d["task"], d["seed"])
        if key not in agents:
            agents[key] = curve(project(runs_root / d["run"], d["task"], d["seed"]) / "data.csv", task)
        a, c = agents[key], curve(p, task)
        k = d["after"]
        if k >= len(a):
            continue
        aa, ac = auc(a, k), auc(c, k)
        rows.append(dict(run=d["run"], task=d["task"], seed=d["seed"], after=k, budget=len(a),
                         actual=d["actual"], counterfactual=d["cf"], mode=d["mode"],
                         auc_agent=round(aa, 3), auc_cf=round(ac, 3),
                         reduction_pct=round(100 * (1 - aa / ac), 2) if ac > 0 else float("nan"),
                         final_agent=round(a[-1], 3), final_cf=round(c[-1], 3)))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list")
    s.add_argument("--runs", type=Path, nargs="+", required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("branch")
    s.add_argument("--decisions", type=Path, required=True)
    s.add_argument("--runs-root", type=Path, default=Path("benchmark/runs"))
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--timeout", type=int, default=2700)
    s = sub.add_parser("auc")
    s.add_argument("--decisions", type=Path, required=True)
    s.add_argument("--runs-root", type=Path, default=Path("benchmark/runs"))
    s.add_argument("--branches", type=Path, required=True)
    s.add_argument("--csv", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "list":
        decs = [d for r in a.runs for d in decisions(r)]
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(decs, indent=1))
        kept = [d for d in decs if "proposal" in d]
        print(f"{len(decs)} decisions, {len(kept)} with a counterfactual "
              f"({sum(d['mode'] == 'continue' for d in kept)} continued, the rest restarted)")
    elif a.cmd == "branch":
        run_branches(json.loads(a.decisions.read_text()), a.runs_root.resolve(), a.out.resolve(), a.workers, a.timeout)
    else:
        rows = auc_table(json.loads(a.decisions.read_text()), a.runs_root, a.branches)
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for run in sorted({r["run"] for r in rows}):
            x = np.array([r["reduction_pct"] for r in rows if r["run"] == run])
            print(f"{run}: n={len(x)} median {np.median(x):.1f}%  mean {x.mean():.1f}%  "
                  f"positive {np.mean(x > 0):.0%}")


if __name__ == "__main__":
    main()
