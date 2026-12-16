"""Evaluate one candidate on one node, one process per target molecule.

A candidate is 72 independent single-threaded searches, so a whole node runs all of them at
once and the candidate's wall time is its slowest molecule, never the sum. That also bounds a
candidate by the evaluator's own per-target cap rather than by how many waves the node needs.
Packing several candidates onto one node instead is what exhausted its memory: each process
holds the ONNX models and the ZINC stock. Writes an exit-code file; scoring stays in campaign.py.
"""

import argparse
import csv
import os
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


def workers_for(targets, cores, per_worker_gb, fraction):
    """One worker per target, unless cores or memory say fewer.

    Beyond one worker per target there is nothing left to run in parallel, so the target count
    is the natural ceiling; memory is the one that actually binds on a fat node."""
    budget = memory_gb() * fraction
    allowed = int(budget // per_worker_gb) if budget else cores
    return max(1, min(targets, cores, allowed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="one case directory")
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

    source = args.case.parent / "program.py"
    if not source.is_file():
        raise SystemExit(f"No program.py beside {args.case}")
    if (args.case / "result.json").is_file():
        print(f"{args.case.name} already scored", flush=True)
        return
    with args.targets.open() as handle:
        count = sum(1 for _ in csv.DictReader(handle))

    workers = workers_for(count, args.cores, args.memory_per_worker_gb, args.memory_fraction)
    print(f"{args.case.name}: {count} targets, {workers} workers "
          f"({args.cores} cores, {memory_gb():.0f} GB node)", flush=True)

    code = evaluate(args.assets, source, args.case / "settings.json", args.case / "evaluation",
                    args.targets, args.trial, workers, args.image, args.share_net)
    (args.case / "exit-code").write_text(f"{code}\n")
    print(f"{args.case.name} exit {code}", flush=True)


if __name__ == "__main__":
    main()
