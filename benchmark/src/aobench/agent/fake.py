"""A scripted stand-in for the agent, to test the harness without model calls.

Run in the workspace with the harness's prompt on stdin, it does what a call
must: write a proposal and a decision, and validate. Each block is 25% of the
budget (at least 5) of uniform random points, and the blocks alternate between
the two kinds of proposal: an optimizer written to work/, and listed points.
"""
import csv
import json
import random
import re
import subprocess
import sys
from pathlib import Path

OPTIMIZER = '''import pickle
import random


class Optimizer:
    batch = True

    def __init__(self, space, seed=0):
        self.bounds, self.rng = space["bounds"], random.Random(seed)
        self.pool = len(space["candidates"]) if space.get("indexed_pool") else 0
        self.asked = set()

    def ask(self, n):
        if self.pool:  # a candidates file: pick rows by index, never one this optimizer already gave
            left = [i for i in range(self.pool) if i not in self.asked]
            got = self.rng.sample(left, min(n, len(left)))
            self.asked.update(got)
            return got
        return [[self.rng.uniform(lo, hi) for lo, hi in self.bounds] for _ in range(n)]

    def tell(self, X, y, g):
        pass

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            return pickle.load(f)
'''


def main():
    prompt = sys.stdin.read()
    used, budget, remaining = map(int, re.search(r"(\d+) of (\d+) measurements are used; (\d+) remain", prompt).groups())
    project = Path(".agentoptimizer")
    n = min(remaining, max(5, budget // 4))
    block = used // max(5, budget // 4)
    if block % 2 == 0:
        (project / "work" / "random_points.py").write_text(OPTIMIZER)
        proposal = {"script": "work/random_points.py", "label": f"rs{block}", "args": {"seed": block},
                    "n_points": n, "state": "restart"}
    else:
        space = json.loads((project / "space.json").read_text())
        rng = random.Random(f"{block}:{used}")  # not just the block: a repeated call must not repeat the block
        if space.get("indexed_pool"):  # list rows of the candidates file, skipping those already tested
            names = [v["name"] for v in space["variables"]]  # candidates.csv may carry other columns too
            with open(project / "candidates.csv", newline="") as f:
                rows = [{k: r[k] for k in names} for r in csv.DictReader(f)]
            with open(project / "data.csv", newline="") as f:
                tested = {r["candidate"] for r in csv.DictReader(f) if r.get("candidate")}
            points = rng.sample([r for i, r in enumerate(rows) if str(i) not in tested], n)
        else:
            points = [{v["name"]: rng.uniform(v["low"], v["high"]) for v in space["variables"]} for _ in range(n)]
        proposal = {"label": f"listed{block}", "points": points}
    (project / "agent" / "proposal.json").write_text(json.dumps(proposal))
    (project / "agent" / "decision.md").write_text(
        f"**Budget:** {used} used / {budget} total; {remaining} remaining.\n"
        f"**Rationale:** fake agent: {n} uniform random points.\n**Review:** nothing.\n")
    (project / "agent" / "context.md").write_text(f"Fake agent; {used} used.\n")
    return subprocess.run(["skill/aopt", "validate"]).returncode


if __name__ == "__main__":
    sys.exit(main())
