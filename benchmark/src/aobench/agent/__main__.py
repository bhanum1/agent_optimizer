"""python -m aobench.agent: run the agent harness on benchmark tasks (see aobench/agent/__init__.py)."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..run import FLOOR
from ..creatures import CREATURES
from ..ligands import LIGANDS
from ..reactions import REACTIONS
from ..tasks import SPECS
from . import sandbox
from . import __doc__ as DOC
from .campaign import Campaign


def todo(folder: Path, seed: int, retry_stopped: bool) -> bool:
    """Whether a campaign still has work: it never ended, or it stopped early and `retry_stopped` is set."""
    end = folder / f"seed_{seed}" / "end.json"
    if end.is_file():
        return retry_stopped and json.loads(end.read_text())["reason"] != "budget"
    return not (folder / f"seed_{seed}.csv").exists()  # a CSV with no end.json: an older run, finished


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m aobench.agent", description=DOC,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="results and logs (same layout as the baselines)")
    p.add_argument("--work", type=Path, help="agent workspaces (default: <out>/workspaces)")
    # Tasks on real measured data are opt-in: they are not in the default task list.
    measured = [k + m for k in (*REACTIONS, *LIGANDS, *CREATURES) for m in ("", "_blind")]
    p.add_argument("--tasks", nargs="*", default=list(SPECS), choices=list(SPECS) + measured)
    p.add_argument("--seeds", type=int, default=1, help="seeds 0..n-1")
    p.add_argument("--seed", type=int, help="run only this seed (instead of --seeds)")
    p.add_argument("--agent", default="claude", choices=["claude", "fake"])
    p.add_argument("--model")
    p.add_argument("--effort")
    p.add_argument("--workers", type=int, default=1, help="campaigns run at once")
    p.add_argument("--call-timeout", type=float, default=3600, help="seconds per agent call")
    p.add_argument("--max-calls", type=int, default=200, help="agent calls per campaign")
    p.add_argument("--budget-frac", type=float,
                   help="give each task this fraction of its budget (rounded, at least 1); use its own --out")
    p.add_argument("--skill-overlay", type=Path,
                   help="a folder of files copied over the skill's in each workspace (e.g. a variant METHOD.md)")
    p.add_argument("--fresh", action="store_true",
                   help="start interrupted campaigns again instead of resuming them from their workspace")
    p.add_argument("--retry-stopped", action="store_true",
                   help="also resume campaigns that stopped before the budget (failures, api, calls)")
    a = p.parse_args(argv)
    a.work = a.work or a.out / "workspaces"
    if a.agent == "claude" and not (sandbox.available() and shutil.which("claude")):
        p.error("the claude agent needs its sandbox (bwrap on Linux, sandbox-exec on macOS) and `claude` on PATH")
    seeds = [a.seed] if a.seed is not None else range(a.seeds)
    jobs = [(t, s) for t in a.tasks for s in seeds if todo(a.out / t / "agent", s, a.retry_stopped)]
    print(f"{len(jobs)} campaigns to run", flush=True)

    def one(job):
        t, s = job
        t0 = time.time()
        stem = t.removesuffix("_blind")
        own = (SPECS.get(t) or REACTIONS.get(stem) or LIGANDS.get(stem) or CREATURES[stem]).budget
        budget = max(1, round(a.budget_frac * own)) if a.budget_frac else None
        c = Campaign(t, s, a.out, a.work, a.agent, a.model, a.effort, a.call_timeout, a.max_calls, budget)
        c.skill_overlay = a.skill_overlay
        try:
            reason = c.run(resume=not a.fresh)
        except Exception as e:
            reason = f"error: {e}"
        score = np.log10(max(c.regret, FLOOR)) if c.rows else float("nan")
        print(f"{t} seed {s}: {reason}, {len(c.rows)}/{c.budget} evaluations, "
              f"log10 regret {score:.2f}, {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, jobs))


if __name__ == "__main__":
    main()
