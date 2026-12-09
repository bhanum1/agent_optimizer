"""LABS: the low-autocorrelation binary sequence problem, run by the agent with few guardrails.

    python -m aobench.labs.trillium setup                      # once: the cluster's Python
    ssh -fN trillium                                           # your MFA'd connection
    python -m aobench.labs --out benchmark/runs/labs --n 460 --hours 12 --slurm --node-hours 48 --max-nodes 4
    python -m aobench.labs --out benchmark/runs/labs_gpu --n 498 --hours 4 --slurm --gpu --node-hours 8 --max-nodes 2 \
        --seed-file benchmark/src/aobench/labs/seeds_2026.csv
    python -m aobench.labs --out benchmark/runs/labs_try --n 64 --hours 0.05 --agent fake      # no model, no cluster
    python -m aobench.labs --out benchmark/runs/front --lengths 450-1010 --hours 24 --node-hours inf --usd-cap 200

Find a +/-1 sequence s of length N with the lowest energy
E(s) = sum_{k=1}^{N-1} C_k^2, C_k = sum_{i=1}^{N-k} s_i s_{i+k}.
A frontier campaign (--lengths) asks for every length in a range at once, against the
best public sequences in front_refs.csv (papers, unreviewed deposits and the Legendre construction).

The objective is known and cheap, so evaluations are not the budget. The agent runs the
campaign itself, call after call (each a fresh, sandboxed `claude -p` on this machine):
it writes code in work/, asks the harness to submit jobs (agent/request.json: command,
nodes, minutes, when to wake it), and writes scripts to analyse what has come back. The
harness submits the jobs (Slurm over your SSH connection, or this machine), watches
them, and calls the agent again when its wake condition is met. The agent never holds
the cluster connection.

The one fixed interface for results is a job's $LABS_OUT/claims.csv: the sequences it
claims are good. The harness re-scores every claim here, exactly, and appends the
distinct ones to results/ledger.csv; everything else a job writes is copied back as it
is, in a format of the agent's choosing. BRIEF.md (brief.py), written into the
workspace, is the whole contract.

The harness enforces only: the campaign's wall-clock (agent calls included; time when
every active job is only queued does not count), a node-hour budget, the most nodes at
once, and a job's time limit. Everything else is the agent's choice.

This is a simpler take on the LABS controller in Mahyar Rajabi's cheapest_lunch
repository (branch labs-killarney), without its per-block time limits, patience stops,
report caps or cost caps. It does not use `aopt`: the request and the ledger replace
proposal.json and data.csv, which do not scale to this many sequences.

Layout, per campaign:

    <out>/workspaces/<id>/        the agent's workspace (BRIEF.md lists its files)
      work/ agent/ jobs/<name>/ results/ decisions.md status.json
    <out>/labs<N>/seed_<s>/
      calls.jsonl                 one line per agent call: cost, time, request, feedback
      calls/NNN/                  prompt, event stream, transcript.md, the agent's outputs
      transcript.md               every call's reasoning, one after another
      ledger.csv, jobs.csv, best.json   copied from the workspace at the end
      end.json                    why the campaign ended: time, target, stopped, idle, calls, disconnected

A campaign that ended (end.json) is skipped; any other is started again from scratch.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

RECORDS = Path(__file__).with_name("records.json")
SEEDS_2026 = Path(__file__).with_name("seeds_2026.csv")  # the 35 sequences of arXiv 2607.09688, Table 3
FRONT_REFS = Path(__file__).with_name("front_refs.csv")  # the best published sequence per length, 450 to 1010


def energy(bits: str) -> int:
    """E of a sequence written as a string of 0s and 1s (1 is +1, 0 is -1), computed exactly."""
    s = np.where(np.frombuffer(bits.encode(), dtype=np.uint8) == ord("1"), 1, -1).astype(np.int64)
    c = np.correlate(s, s, "full")[len(s):]  # C_1 .. C_{N-1}
    return int(np.dot(c, c))


def merit_factor(n: int, e: int) -> float:
    return n * n / (2 * e)


def record(n: int) -> dict | None:
    """The best known sequence of length n, if one is on file: n, energy, bits, source."""
    for r in json.loads(RECORDS.read_text()):
        if r["n"] == n:
            return {**r, "bits": format(int(r["hex"], 16), f"0{n}b")}
    return None


def front_refs(lengths: list[int]) -> dict[int, dict]:
    """The best published sequence of each length in `lengths` that has one: n, energy, bits, source."""
    want = set(lengths)
    with open(FRONT_REFS) as f:
        rows = [r for r in csv.DictReader(f) if int(r["n"]) in want]
    return {int(r["n"]): {"n": int(r["n"]), "energy": int(r["energy"]), "hex": r["hex"], "source": r["source"],
                          "bits": format(int(r["hex"], 16), f"0{r['n']}b")} for r in rows}
