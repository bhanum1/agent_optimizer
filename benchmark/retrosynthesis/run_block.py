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
    args = parser.parse_args()

    source = args.block / "program.py"
    if not source.is_file():
        raise SystemExit(f"No program.py in {args.block}")
    cases = pending(args.block)
    if not cases:
        print("nothing to do", flush=True)
        return
    workers = max(1, args.cores // len(cases))
    print(f"{len(cases)} cases x {workers} workers on {args.cores} cores", flush=True)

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
