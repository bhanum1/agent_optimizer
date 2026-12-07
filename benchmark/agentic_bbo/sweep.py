"""Run AgenticBBO-Bench's numerical baselines on our tasks, then export them in our format.

    python benchmark/agentic_bbo/sweep.py --raw benchmark/runs/agentic_bbo_raw \
        --out benchmark/runs/agentic_bbo_main --seeds 5 --workers 7

Runs every task x algorithm x seed through run.py, each in its own process, longest jobs first.
A finished run (summary.json) is skipped and an interrupted one is resumed, so the same command
continues a stopped sweep. Then every finished run is exported as
`<out>/<task>/<algorithm>/seed_<s>.csv`. Run it with the system Python from the repository root:
it calls `uv run` for each job.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ["ill_conditioned", "ill_conditioned_noisy", "noise_dominated", "plateaus", "few_evals_10d",
         "unstructured_2d"]
BUDGET = {"few_evals_10d": 300, "unstructured_2d": 60}  # the rest are 1500
ALGORITHMS = ["sobol", "cma_es", "gp_ei", "turbo", "tpe", "local_perturbation"]
SLOW = {"gp_ei": 4, "turbo": 3, "tpe": 2}  # rough relative cost per evaluation, for ordering
BASE = ["uv", "run", "-q", "--offline", "--project", str(ROOT / "external/agentic-bbo"), "--with", "ioh==0.3.22",
        "python", str(ROOT / "benchmark/agentic_bbo/run.py")]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, required=True, help="their run folders go here")
    p.add_argument("--out", type=Path, required=True, help="exported CSVs, in our format")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--algorithms", nargs="+", default=ALGORITHMS)
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args(argv)
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "benchmark/src")}
    jobs = [(t, m, s) for t in a.tasks for m in a.algorithms for s in range(a.seeds)]
    jobs.sort(key=lambda j: -SLOW.get(j[1], 1) * BUDGET.get(j[0], 1500) ** (2 if j[1] == "gp_ei" else 1))

    def go(job):
        t, m, s = job
        run_dir = a.raw / t / m / f"seed_{s}"
        if (run_dir / "summary.json").exists():
            return job, "done", 0.0
        args = ["--task", f"aobench_{t}", "--algorithm", m, "--seed", str(s), "--output", str(run_dir)]
        if (run_dir / "settings.json").exists():
            args.append("--resume")
        start = time.time()
        r = subprocess.run(BASE + args, capture_output=True, text=True, env=env, cwd=ROOT)
        status = "ok" if r.returncode == 0 else "FAILED: " + r.stderr.strip().splitlines()[-1][:200]
        return job, status, time.time() - start

    crashed = []
    with ThreadPoolExecutor(a.workers) as ex:
        for (t, m, s), status, dt in ex.map(go, jobs):
            if status.startswith("FAILED"):
                crashed.append((t, m, s, status))
            if status != "done":
                print(f"{t:22s} {m:18s} seed {s}  {status}  {dt / 60:.1f} min", flush=True)
    # A crash (their optimizer raising mid-run) is a result: the run keeps its incumbent to the end of
    # the budget, and is listed in <out>/crashed.csv.
    crashed_dirs = {a.raw / t / m / f"seed_{s}" for t, m, s, _ in crashed}
    finished = [d for d in sorted(a.raw.glob("*/*/seed_*")) if (d / "summary.json").exists()]
    for dirs, extra in ((finished, []), (sorted(crashed_dirs), ["--pad-crashed"])):
        by_method: dict[str, list[Path]] = {}
        for d in dirs:
            by_method.setdefault(d.parent.name, []).append(d)
        for m, ds in by_method.items():
            subprocess.run(BASE + ["export", *map(str, ds), "--out", str(a.out), "--method", m, *extra],
                           check=True, capture_output=True, env=env, cwd=ROOT)
    if crashed:
        a.out.mkdir(parents=True, exist_ok=True)
        log = a.out / "crashed.csv"
        old = log.read_text().splitlines()[1:] if log.exists() else []
        rows = sorted(set(old) | {f"{t},{m},{s},{len((a.raw / t / m / f'seed_{s}' / 'trials.jsonl').read_text().splitlines())},"
                                  + f'"{err[8:]}"' for t, m, s, err in crashed})
        log.write_text("task,algorithm,seed,evaluations,error\n" + "\n".join(rows) + "\n")
    print(f"exported {len(finished)} finished and {len(crashed)} crashed runs to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
