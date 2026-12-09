"""A scripted stand-in for the agent on LABS, to test the harness without model calls.

Each call reads the ledger with a script, as a real agent would, and submits one job: a
short single-flip local search that appends its improvements to claims.csv. Set
LABS_FAKE_SECONDS to the search's length (default 5) and LABS_FAKE_MINUTES to the job's
time limit (default 1); a search longer than the limit tests SIGTERM and the kill.
LABS_FAKE_MAX_MINUTES sets the wake's max_minutes, LABS_FAKE_WAKE its `on` (default any).
LABS_FAKE_CANCEL=1 also cancels every running or queued job in the same request.
LABS_FAKE_COMMAND, if set, runs before the search in each job (e.g. a GPU check).
LABS_FAKE_COST: the USD each call reports in its result event (default 0), to test --usd-budget.
LABS_FAKE_STOP=1 also asks the harness to stop the campaign.
LABS_FAKE_CORES: the job's `cores` (local jobs; default: all that are free).
In a frontier campaign (--lengths) each restart of the search picks a random length.
"""
import json
import os
import re
import sys
from pathlib import Path

SEARCH = '''import os, random, signal, sys, time
import numpy as np

out = os.environ["LABS_OUT"]
lo = int(os.environ.get("LABS_N") or os.environ["LABS_N_MIN"])
hi = int(os.environ.get("LABS_N") or os.environ["LABS_N_MAX"])
seconds = float(sys.argv[1])
stop = min(time.time() + seconds, float(os.environ["LABS_DEADLINE"]))
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
rng = random.Random(os.environ["LABS_JOB"])


def energy(s):
    c = np.correlate(s, s, "full")[len(s):]
    return int(np.dot(c, c))


with open(os.path.join(out, "claims.csv"), "a") as claims:
    claims.write("sequence,energy\\n")
    best = {}
    while time.time() < stop:
        n = rng.randint(lo, hi)
        s = np.array([rng.choice((-1, 1)) for _ in range(n)], dtype=np.int64)
        e = energy(s)
        improved = True
        while improved and time.time() < stop:
            improved = False
            for i in rng.sample(range(n), n):
                s[i] = -s[i]
                e2 = energy(s)
                if e2 < e:
                    e, improved = e2, True
                else:
                    s[i] = -s[i]
        if n not in best or e < best[n]:
            best[n] = e
            claims.write("".join("1" if v > 0 else "0" for v in s) + f",{e}\\n")
            claims.flush()
'''


def main():
    prompt = sys.stdin.read()
    call = int(re.search(r"Status \(call (\d+)", prompt).group(1))
    head, *rows = Path("results/ledger.csv").read_text().splitlines()
    col = head.split(",").index("energy")
    best = min((int(r.split(",")[col]) for r in rows), default=None)
    Path("work/search.py").write_text(SEARCH)
    seconds = float(os.environ.get("LABS_FAKE_SECONDS", 5))
    minutes = float(os.environ.get("LABS_FAKE_MINUTES", 1))
    command = f'"$LABS_PYTHON" search.py {seconds}'
    if os.environ.get("LABS_FAKE_COMMAND"):
        command = os.environ["LABS_FAKE_COMMAND"] + " && " + command
    job = {"name": "flip", "command": command, "nodes": 1, "minutes": minutes}
    if os.environ.get("LABS_FAKE_CORES"):
        job["cores"] = int(os.environ["LABS_FAKE_CORES"])
    request = {"submit": [job], "wake": {"on": os.environ.get("LABS_FAKE_WAKE", "any")}}
    if os.environ.get("LABS_FAKE_CANCEL"):  # replace the running job: tests a cancel and a submit together
        request["cancel"] = re.findall(r"^  - (\S+): (?:RUNNING|PENDING)", prompt, re.M)
    if "LABS_FAKE_MAX_MINUTES" in os.environ:  # wake while the job runs, to see its claims so far
        request["wake"]["max_minutes"] = float(os.environ["LABS_FAKE_MAX_MINUTES"])
    if os.environ.get("LABS_FAKE_STOP"):
        request["stop"] = True
    Path("agent/request.json").write_text(json.dumps(request))
    Path("agent/decision.md").write_text(f"Fake agent, call {call}: {len(rows)} ledger rows, best {best}; "
                                         f"one {seconds:g} s local search.\n")
    Path("agent/context.md").write_text(f"Fake agent; best {best}.\n")
    print(json.dumps({"type": "result", "num_turns": 1, "duration_ms": 0, "is_error": False,
                      "total_cost_usd": float(os.environ.get("LABS_FAKE_COST", 0))}))


if __name__ == "__main__":
    main()
