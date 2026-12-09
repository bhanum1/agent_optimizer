"""BRIEF.md: the whole contract between the agent and the LABS harness, written into the workspace."""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from collections import Counter

from ..agent import sandbox
from . import merit_factor
from .trillium import CUDA_MODULES, GPUS, MAX_JOB_MINUTES, PARTITION_NOTES, Local

REQUEST = """{
  "submit": [{"name": "tabu-a", "command": "bash run.sh 3600", "nodes": 1, "minutes": 60}],
  "cancel": ["003-tabu-old"],
  "wake": {"on": "any", "max_minutes": 30},
  "stop": false
}"""


def spans(lengths) -> str:
    """450, 451, 452, 573 -> '450-452, 573'."""
    out, run = [], []
    for n in sorted(lengths):
        if run and n != run[-1] + 1:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
            run = []
        run.append(n)
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ", ".join(out)


def brief(c) -> str:
    n = c.n
    lo, hi = c.lengths[0], c.lengths[-1]
    local = isinstance(c.executor, Local)
    if not n:
        held = Counter(r["source"] for r in c.refs.values())
        gaps = len(c.lengths) - len(c.refs)
        known = (
            (f"The best public sequences are known to the harness at {len(c.refs)} of these {len(c.lengths)} lengths"
             + (f" ({spans(c.refs)})" if gaps else "") + ": for each, the lowest energy found in peer-reviewed papers, "
             "public deposits that were not peer reviewed, and the Legendre construction, re-scored by the harness "
             "(a tie goes to the earliest source). Where each holds the best:\n\n"
             + "".join(f"- {src}: {k} lengths\n" for src, k in held.most_common())
             + "\nThey are rows of the ledger (job `reference`) and do not count as yours."
             + (f" The other {gaps} lengths have no public sequence that the harness knows of." if gaps else "")
             if c.refs else "No public sequences are given for these lengths.")
            + "\n\n`results/front.csv` has one row per length: the best public sequence (if any) and the best "
              "sequence your jobs have found, updated as their claims are verified.\n\n"
              "**The goal.** Lower the best known energy at as many lengths as you can. A length counts when you beat "
              "its best public sequence (E has the same value modulo 4 for every sequence of a length, so beating it "
              "means at least 4 lower)"
            + (". A length with none counts when you set one, judged by its merit factor" if gaps else "")
            + ". Where to spend effort is yours to decide. The campaign runs until its time is up (see Limits); "
              "you cannot end it early.")
    elif c.ref:
        head = (f"The best known sequence (to the harness) has E = {c.ref['energy']} (merit factor "
                f"{merit_factor(n, c.ref['energy']):.4f}), from {c.ref['source']}. In hex (left-pad to {n} bits, 1 is +1): "
                f"`{c.ref['hex']}`. It is the first row of the ledger. ")
        known = head + (
            f"It is a proven optimum (exhaustive search): nothing beats it. The goal is to find a sequence with "
            f"E = {c.target} yourself (the reference row does not count), and the campaign ends when one is verified."
            if c.ref.get("proven") else
            f"E has the same value modulo 4 for every sequence of length {n}, so beating it means E <= {c.target}"
            + (", and the campaign ends when a sequence that good is verified." if c.stop_at_target else
               (". The campaign does not end there: it runs until its USD budget is spent (see Limits), and the goal "
                "is the lowest energy you can find." if c.usd_budget is not None else
                ". The campaign does not end there: it runs until its time or node-hours are spent (or you stop it), "
                "and the goal is the lowest energy you can find."))
            + " It is a literature value, not a proven optimum.")
    else:
        known = "No best known sequence is given for this length."
    if c.start:
        known += (f"\n\nAlso known: E = {c.start['energy']} (merit factor {merit_factor(n, c.start['energy']):.4f}), "
                  f"found by {c.start['source']}. In hex: `{c.start['hex']}`. It is a row of the ledger (job "
                  f"`earlier`) and does not count as found by your jobs.")
    if c.seeds:
        own = sum(r["n"] in c.lengths for r in c.seeds)
        lengths = sorted({r["n"] for r in c.seeds})
        known += (f"\n\nKnown good sequences: `results/seeds.csv` has {len(c.seeds)} published or given sequences "
                  f"(lengths {lengths[0]} to {lengths[-1]}, {f'nearest to {n} first' if n else 'by length'}; "
                  f"columns n, energy, merit_factor, hex, "
                  f"source; hex left-pads to n bits, 1 is +1). Energies were re-scored by the harness. "
                  + ((f"The one of length {c.label} is also in the ledger" if own == 1 else
                      f"The {own} of length {c.label} are also in the ledger")
                     + " (job `seed`, or `reference` if it is the same sequence); seeds do not count as found by your jobs. "
                     if own else "")
                  + "Use them as you see fit.")
    if c.carry:
        known += ("\n\n**Carried over.** This campaign carries on from an earlier one on the same problem that was cut "
                  "short (its cluster connection failed). Its code is already in `work/`; its decision log, notes, "
                  "results and job outputs are in `previous/` (`previous/decisions.md` first). Its clock and budget "
                  "do not carry over; its sequences are not in this ledger. Reuse or replace any of it.")
    here_gpus = sandbox.gpus()
    nvcc = (re.search(r"release ([\d.]+)", subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout)
            if shutil.which("nvcc") else None)
    nvcc = nvcc and nvcc.group(1)
    gpu_note = (
        f" **GPUs.** These nodes have NVIDIA GPUs, all of them the job's (`LABS_GPUS` says how many; "
        f"`nvidia-smi` lists them). Load CUDA in the job with `module load {CUDA_MODULES}` and build there with "
        f"`nvcc` (`-arch=sm_90` for H100, `-arch=sm_100` for B200, or both with `-gencode`). "
        + (f"This machine's own GPU (see above) runs the same CUDA code: test correctness and rough speed here, "
           f"in your call, before spending cluster GPU-hours." if here_gpus else
           f"This machine has no NVIDIA GPU, so CUDA code cannot be run here: test it with a short job first."))
    system, arch = platform.system(), platform.machine()
    machine = (f"{'macOS' if system == 'Darwin' else system} {arch}, {os.cpu_count()} cores, internet allowed"
               + (f"; NVIDIA GPU: {', '.join(here_gpus)}" + (f", `nvcc` {nvcc}" if nvcc else "") if here_gpus else "")
               + (". Use this machine freely for small tests in your calls (compiling, correctness, short CPU "
                  "or GPU runs of a few minutes): they cost no cluster time"
                  + (", but they do count against the campaign clock" if c.hours != float("inf") else "")
                  if here_gpus and not local else ""))
    where = (
        f"Your calls and your jobs both run on this machine ({machine}). A job runs in "
        f"a snapshot of `work/`, as on a cluster. Jobs run at once as long as their `cores` fit in the "
        f"{c.executor.cores} the harness gives them; your calls use the same machine."
        + (" The GPU is shared by your calls and every job running at once (`LABS_GPUS` says how many there are)."
           if here_gpus else "")
        if local else
        f"Your calls run on this machine ({machine}). Jobs run on the cluster's compute "
        "nodes (Linux x86-64, no internet): have the job build its programs from source (`cc`/`gcc` and `make` "
        "are there), since a binary built here may not run there. A short job on one node is the way to test "
        "something on the cluster itself. " + " ".join(PARTITION_NOTES[p] for p in c.executor.partitions if p in PARTITION_NOTES)
        + (gpu_note if any(GPUS.get(p) for p in c.executor.partitions) else ""))
    partitions = c.executor.partitions
    gpu_limit = (f" Also at most {c.gpu_budget:g} GPU-hours: a job commits nodes x GPUs per node x its time limit "
                 f"({', '.join(f'{p}: {GPUS[p]} GPUs' for p in partitions if GPUS.get(p))})."
                 if c.gpu_budget is not None else "")
    carry_row = ("| `previous/` | the earlier campaign's decisions, notes, results and job outputs | harness |\n"
                 if c.carry else "")
    seeds_row = ("| `results/seeds.csv` | known good sequences, any length: `n,energy,merit_factor,hex,source` | harness |\n"
                 if c.seeds else "")
    best_row = ("| `results/best.json` | the best verified sequence | harness |\n" if n else
                "| `results/front.csv` | one row per length: `n,public_energy,public_merit_factor,your_energy,"
                "your_merit_factor,gain,your_hex` (gain = public - yours: above 0 beats it) | harness |\n")
    ledger = (f"`seconds,job,energy,hex` (hex left-pads to {n} bits)" if n else
              "`seconds,job,n,energy,hex` (hex left-pads to n bits)")
    target_end = (", and ends the campaign as soon as the target is verified"
                  if c.ref and c.stop_at_target else "")
    limits = []
    if c.usd_budget is not None:
        limits.append(f"- **Money:** ${c.usd_budget:g} for your calls in all (API prices; each prompt says how much is "
                      "left, and a call is cut off when it would spend the rest). This is the only end of the "
                      "campaign: it runs until the money is spent, and then jobs still running are cancelled. Your "
                      "calls cost money and your jobs do not, so put long searches in jobs and keep calls lean.")
    if c.hours != float("inf"):
        limits.append(f"- **Time:** {c.hours:g} hours in all, your calls included. Time when every active job is only "
                      "waiting in the\n  queue does not count. At the end, jobs still running are killed at their time limit.")
    if c.node_budget != float("inf"):
        limits.append(f"- **Compute:** at most {c.node_budget:g} node-hours committed in all; a job commits nodes × its "
                      f"time limit while\n  it is active, and the time it actually used once it ends.{gpu_limit} At most "
                      f"{c.max_nodes} node(s) running or queued\n  at once.")
    elif local:
        limits.append(f"- **Compute:** this machine's {c.executor.cores} cores, shared by the jobs running at once, with "
                      f"no node-hour limit; a job's time limit is at most {MAX_JOB_MINUTES // 60} hours.")
    else:
        limits.append(f"- **Compute:** {c.max_nodes} node(s) running at once, with no node-hour limit; a job's time "
                      f"limit is at most {MAX_JOB_MINUTES // 60} hours.{gpu_limit}")
    limits = "\n".join(limits)
    task = (f"Find a sequence s of {n} values, each +1 or -1, with the lowest energy" if n else
            f"For every length N from {lo} to {hi}, find a sequence s of N values, each +1 or -1, with the lowest energy")
    return f"""# LABS campaign, N = {n or f"{lo} to {hi}"}

## The problem

{task}

    E(s) = sum_{{k=1}}^{{N-1}} C_k^2,   C_k = sum_{{i=1}}^{{N-k}} s_i s_{{i+k}}.

The merit factor is F = N^2 / (2E). E is an integer and deterministic, and cheap to compute: evaluate it as
often as you like. Negating s, reversing s, and negating every other entry leave E unchanged.

{known}

A sequence is written as a string of {n or 'N'} characters `0`/`1`, in order, where 1 is +1 and 0 is -1.

## Use every advantage

This is not a blind benchmark. Anything that helps you find a better sequence is fair:

- **The literature.** Search the web and read papers (WebSearch, WebFetch, or `curl` for PDFs). LABS has been
  studied for decades: published methods (memetic tabu search, self-avoiding walks, branch and bound, ...), their
  tuned parameters, known optima for small N, best known sequences for larger N, skew-symmetric and other
  structured constructions, and open-source solvers. Read them, reuse them, build on them.
- **Known sequences.** Start from published sequences for {'this or nearby lengths' if n else 'these or nearby lengths'}, extend or truncate them,
  or seed searches with them. Claims are judged only by their energy.
- **The objective itself.** The energy is fully specified above: analyse it, derive incremental updates,
  exploit its symmetries and structure, restrict the search to subspaces you believe in.
- **Software.** Write code in any language, download or build open-source code, install packages (into a
  virtual environment in `work/` here; a job must fetch nothing from the internet if the cluster has none).

## How the campaign works

You are called again and again. Each call starts fresh, with this prompt's status and the files below. In a
call you may read and write files, write and run code (short runs: the call is cut off after
{c.call_timeout / 60:.0f} minutes), and then you end it by writing:

- `agent/request.json`: what the harness should do now (below).
- `agent/decision.md`: what you decided and why, in a few lines. It is appended to `decisions.md`.
- `agent/context.md`: notes to your next self, who starts fresh. Rewrite it each call; keep it short.

The harness then cancels and submits jobs as asked, watches them, and calls you again when your wake
condition is met. Waiting costs nothing; long searches belong in jobs, not in your calls.

### agent/request.json

```json
{REQUEST}
```

- `submit`: jobs to start. `name`: letters, digits, `-`, `_`; the harness prefixes the call number
  (`004-tabu-a`), which is the job's name from then on. `command`: a shell command, run in a fresh copy of
  `work/` as it is when the request is carried out. `nodes`: how many nodes (whole nodes{', always 1 here' if local else ''}).
  {f"`cores`: how many of this machine's {c.executor.cores} cores the job may use (default: all that are free); a job that does not fit is refused. " if local else ""}`minutes`: the job's time limit (cut to what the campaign has left).{f' `partition`: one of {partitions}, default {partitions[0]}.' if partitions else ''}
- `cancel`: names of running or queued jobs to stop. Cancels are carried out first, and the harness
  waits for those jobs to end before it checks the submissions, so their nodes can be reused at once.
- `wake`: when to call you again. `on`: `any` (a job ends; the default), `improve` (a job ends, or a running
  job's claims lower the best energy your jobs have found{'' if n else ' at some length'}), `all` (every active job has ended) or `time` (only
  after `max_minutes`). `max_minutes`: call you after this long at the latest, whatever else. The harness
  reads running jobs' claims every couple of minutes while you wait{target_end}. With no job active you are
  called again at once.
- `stop`: {"ignored here: the campaign ends only when its USD budget is spent." if c.usd_budget is not None
           else "ignored here: the campaign ends only when its time is up." if not n
           else "true ends the campaign (active jobs are cancelled)."}

Anything the harness refuses (a limit, a bad field) is reported in your next prompt. All fields are optional.

### A job

Its command finds:

| Variable | Meaning |
|---|---|
{f"| `LABS_N` | {n} |" if n else f"| `LABS_N_MIN`, `LABS_N_MAX` | {lo}, {hi}: the lengths a claim may have |"}
| `LABS_JOB` | the job's name |
| `LABS_OUT` | the folder for everything the job wants to keep, including `claims.csv` |
| `LABS_PYTHON` | a Python with numpy, scipy, pandas, torch and the like |
| `LABS_NODES`, `LABS_CORES` | the nodes it has, and the cores {'it was given' if local else 'per node'} |
| `LABS_GPUS` | GPUs per node (0 without GPUs) |
| `LABS_MINUTES`, `LABS_DEADLINE` | its time limit, and the unix time it ends |

{where}

SIGTERM reaches the command's main process a minute before the time limit (a tenth of the limit for a job
shorter than ten minutes); at the limit everything is
killed. Numerical libraries are set to one thread (`OMP_NUM_THREADS=1` and the like): use processes or set
them yourself.

**The contract: `$LABS_OUT/claims.csv`.** The only thing the harness reads. One sequence per line (an
optional header line `sequence,energy`), optionally followed by a comma and the energy you computed:

    0110100...1,1234
{"" if n else chr(10) + f"A claim's length is its N: any length from {lo} to {hi}, mixed freely in one file." + chr(10)}
Append to it as you go, whole lines only: the harness reads new lines whenever it looks at a job, while the
job runs (every time you are woken) and when it ends. Every claimed sequence is re-scored exactly by the harness;
a wrong energy is not used but counted in the job's summary. Claim what you want to keep: good sequences,
not everything visited. Each claim costs a little: keep it to thousands per job, not millions.

Everything else in `LABS_OUT` (statistics, trajectories, checkpoints, logs: your choice of format) is copied
back to `jobs/<name>/out/` as it is, but not verified.

## Files

| Path | What | Who writes it |
|---|---|---|
| `BRIEF.md` | this contract | harness |
| `status.json` | time left, node-hours{', money spent' if c.usd_budget is not None else ''}, {'best' if n else 'front counts'}, active jobs | harness |
{"| `results/spend.csv` | each call's cost: `call,ended,seconds,turns,usd,usd_total` | harness |" + chr(10) if c.usd_budget is not None else ""}| `results/ledger.csv` | every distinct verified sequence: {ledger} | harness |
{seeds_row}{best_row}| `results/jobs.csv` | one row per job: state, limits, claims, new, best, command | harness |
| `jobs/<name>/summary.json` | that job's state, times, claims verified, new, invalid, wrong energies, best | harness |
| `jobs/<name>/out/` | what the job wrote to `LABS_OUT` | the job |
| `jobs/<name>/slurm.out` | the job's stdout and stderr | the job |
| `jobs/<name>/code/` | {'the snapshot of work/ it ran in' if local else 'not copied back (it stays on the cluster)'} | harness |
{carry_row}| `decisions.md` | every call's decision, request and outcome | harness |
| `work/` | your code: optimizers, job scripts, analysis | you |
| `agent/` | your request, decision and notes | you |

`seconds` in the ledger is campaign time, the clock that the time limit counts.

The ledger and the job folders grow too large to read whole. Look at them through scripts that print what you
need (counts, the best few, distributions, how a job's best improved over time); `$AOPT_PYTHON` here has
numpy and pandas. How your jobs record and summarize their own search is up to you.

## Limits

{limits}
- **Nothing else.** The method, its parameters, how many jobs, how long, how they share the work, what they
  record, how you analyse it and what sources you draw on are yours to decide.
"""
