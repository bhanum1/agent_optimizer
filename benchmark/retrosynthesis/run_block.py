"""Evaluate every unfinished case of one block, filling a whole node.

A block's cases are independent once their settings exist, so the node is a single pool of
cores rather than one pool per case: with C cores and N cases each case gets C//N workers.
Splitting evenly beats running cases one at a time, because a case has only 72 targets and
would leave most of a 192-core node idle. Writes exit-code files; scoring stays in campaign.py.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from isolate import evaluate

HERE = Path(__file__).resolve().parent


def cores_available():
    """Cores this process may use; sched_getaffinity is Linux-only, so fall back for macOS."""
    getter = getattr(os, "sched_getaffinity", None)
    return len(getter(0)) if getter else (os.cpu_count() or 1)


def memory_gb():
    """Memory this job may use, from Slurm if it said, else the machine's."""
    allocated = os.environ.get("SLURM_MEM_PER_NODE")
    if allocated:
        return float(allocated) / 1024
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return float(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return 0.0


def concurrency(cores, cases, per_worker_gb, fraction):
    """Workers per case, capped by memory rather than cores.

    Each worker holds the ONNX models and the ZINC stock, about 5 GB resident, so a 192-core
    node runs out of memory long before it runs out of cores: filling every core once cost a
    whole block to the OOM killer. The fraction leaves room for the staged assets, which sit
    in the job's own RAM disk, and for the parent processes."""
    budget = memory_gb() * fraction
    allowed = int(budget // per_worker_gb) if budget else cores
    total = max(1, min(cores, allowed))
    return max(1, total // cases), total


def pending(block):
    """Cases with settings but no finished evaluation, in order."""
    cases = []
    for case in sorted(block.glob("case-[0-9][0-9][0-9]")):
        if (case / "settings.json").is_file() and not (case / "result.json").is_file():
            cases.append(case)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--targets", type=Path, default=HERE / "training_targets.csv")
    parser.add_argument("--trial", type=Path, default=HERE / "trial.json")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--share-net", action="store_true",
                        help="for batch nodes that cannot create a network namespace")
    parser.add_argument("--cores", type=int, default=cores_available())
    parser.add_argument("--memory-per-worker-gb", type=float, default=6.0,
                        help="resident set of one evaluator worker; measured near 5.3 GB")
    parser.add_argument("--memory-fraction", type=float, default=0.8)
    args = parser.parse_args()

    source = args.block / "program.py"
    if not source.is_file():
        raise SystemExit(f"No program.py in {args.block}")
    cases = pending(args.block)
    if not cases:
        print("nothing to do", flush=True)
        return
    workers, total = concurrency(args.cores, len(cases), args.memory_per_worker_gb,
                                 args.memory_fraction)
    print(f"{len(cases)} cases x {workers} workers = {total} of {args.cores} cores "
          f"({memory_gb():.0f} GB node, {args.memory_per_worker_gb} GB/worker)", flush=True)

    def one(case):
        code = evaluate(args.assets, source, case / "settings.json", case / "evaluation",
                        args.targets, args.trial, workers, args.image, args.share_net)
        (case / "exit-code").write_text(f"{code}\n")
        print(f"{case.name} exit {code}", flush=True)
        return code

    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        list(pool.map(one, cases))


if __name__ == "__main__":
    main()
