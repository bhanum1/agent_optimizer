"""Run AgenticBBO-Bench's agent or baselines on one of our tasks, or export a finished run.

    run.py --task aobench_unstructured_2d --seed 0 --algorithm random --output <dir>
    run.py --task aobench_unstructured_2d --seed 0 --dry-run --output <dir>
    run.py export <run dir> [<run dir> ...] --out benchmark/runs/agentic_bbo [--method agentic_bbo] [--pad-crashed]

Every option of `python -m bbo.run` applies; only the task is ours. See README.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import suite  # noqa: E402
from bbo.experiments import run as bbo_run  # noqa: E402


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["export"]:
        p = argparse.ArgumentParser(prog="run.py export")
        p.add_argument("runs", nargs="+", type=Path)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--method", default="agentic_bbo")
        p.add_argument("--pad-crashed", action="store_true",
                       help="carry a run that crashed before its budget on at its incumbent")
        a = p.parse_args(argv[1:])
        for run_dir in a.runs:
            print(suite.export(run_dir, a.out, a.method, pad=a.pad_crashed))
        return 0
    if "--list-tasks" in argv:
        print("\n".join(suite.TASKS))
        return 0
    if "--suite" not in argv:
        argv = ["--suite", "main", *argv]
    if "--seed" not in argv:
        argv = ["--seed", "0", *argv]
    bbo_run.PaperTask = suite.AobenchTask  # the runner builds its task through this name
    return bbo_run.main(argv, default_suite="main")


if __name__ == "__main__":
    raise SystemExit(main())
