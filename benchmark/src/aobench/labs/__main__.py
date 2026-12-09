"""python -m aobench.labs: run the agent on LABS (see aobench/labs/__init__.py)."""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from ..agent import sandbox
from ..agent.claude import TOOLS, WEB_TOOLS, agent_command, subscription_token, final_event, transcript
from . import __doc__ as DOC
from . import SEEDS_2026, energy, front_refs, merit_factor, record, trillium
from .brief import brief

MAX_IDLE = 3  # calls in a row with nothing running and nothing submitted before the campaign stops
STRAGGLE = 300  # seconds past the deadline before a job still running is cancelled
COLLECT_SECONDS = 120  # how often running jobs' claims are read while the agent waits
INF = float("inf")
NAME = re.compile(r"[A-Za-z0-9_-]{1,40}")

PROMPT = """You are running a search campaign on LABS, {title}. `BRIEF.md` is the whole contract: read it on \
your first call, and again whenever you need it. Decide what to do next, write `agent/request.json`, \
`agent/decision.md` and `agent/context.md`, and stop. The harness carries out the request and calls you again \
when your wake condition is met.

Status (call {call}, {now}):
- {clock}
- {compute}
- {progress}
{jobs}{feedback}"""


@dataclasses.dataclass
class Job:
    name: str
    command: str
    nodes: int
    minutes: int
    partition: str | None
    n: int | tuple[int, int]  # the length, or a frontier campaign's lowest and highest
    local: Path
    id: str = ""
    out: str = ""
    state: str = "SUBMITTED"
    submitted: float = 0.0
    started: float | None = None
    ended: float | None = None
    offset: int = 0  # bytes of claims.csv already verified
    claims: int = 0
    new: int = 0
    invalid: int = 0
    mismatched: int = 0
    best: int | None = None
    gpus: int = 0  # per node
    cores: int = 0  # on this machine: the cores it was given (Slurm jobs have whole nodes)
    improved: int = 0  # claims that lowered the best energy the jobs had found at their length

    @property
    def active(self) -> bool:
        return not self.state.startswith("ENDED")

    def node_hours(self, now: float) -> float:
        """Committed: the full limit while active, the time actually used once ended."""
        if self.active:
            return self.nodes * self.minutes / 60
        return self.nodes * max(0.0, (self.ended or now) - (self.started or self.ended or now)) / 3600


def variants(bits: str) -> set[str]:
    """The sequence's copies under the symmetries that keep E: negation, reversal, alternating negation."""
    flip = {"0": "1", "1": "0"}
    neg = lambda b: "".join(flip[c] for c in b)
    alt = lambda b: "".join(flip[c] if i % 2 else c for i, c in enumerate(b))
    out = set()
    for b in (bits, bits[::-1]):
        for c in (b, neg(b)):
            out |= {c, alt(c)}
    return out


class LabsCampaign:
    def __init__(self, lengths: list[int], seed: int, out: Path, agent: str, model: str | None, effort: str | None,
                 hours: float, node_hours: float, max_nodes: int, call_timeout: float, max_calls: int,
                 reference: bool, executor):
        self.lengths, self.seed, self.hours = lengths, seed, hours
        self.n = lengths[0] if len(lengths) == 1 else None  # None: a frontier campaign, every length at once
        self.label = str(self.n) if self.n else f"{lengths[0]}-{lengths[-1]}"
        self.agent, self.model, self.effort = agent, model, effort
        self.billing = "subscription"  # who pays for the agent's calls: see main's --billing
        self.node_budget, self.max_nodes = node_hours, max_nodes
        self.call_timeout, self.max_calls, self.executor = call_timeout, max_calls, executor
        if self.n:
            ref = record(self.n) if reference else None
            self.refs = {self.n: ref} if ref else {}
        else:
            self.refs = front_refs(lengths) if reference else {}
        self.ref = self.refs.get(self.n) if self.n else None
        # A proven optimum can only be matched; a literature best is beaten by the next energy down (E mod 4 is fixed).
        self.target = (self.ref["energy"] if self.ref.get("proven") else self.ref["energy"] - 4) if self.ref else None
        self.logs = out / f"labs{self.label}" / f"seed_{seed}"
        # An opaque name: the host path appears in the sandbox command line, which the agent can read.
        name = hashlib.sha256(f"{out.resolve()}|labs{self.label}|{seed}".encode()).hexdigest()[:16]
        self.workspace = (out / "workspaces").resolve() / name
        self.jobs: list[Job] = []
        self.seen: set[str] = set()  # verified sequences
        self.bests: dict[int, tuple[int, str]] = {}  # per length: the best verified energy and sequence
        # Per length, the best the jobs found: references, seeds and their symmetric copies don't count.
        self.founds: dict[int, tuple[int, str]] = {}
        self.copies = set().union(*(variants(r["bits"]) for r in self.refs.values()))
        self.gains = 0  # claims that lowered a length's best found: wait()'s `improve`
        self.paused = 0.0  # seconds the campaign only waited on the queue: they do not count
        self.stop_at_target = True  # see main's --keep-going
        self.gpu_budget: float | None = None  # see main's --gpu-hours
        self.resume_note = ""  # see main's --resume-note
        self.carry: Path | None = None  # see main's --carry: an earlier campaign's workspace
        self.start: dict | None = None  # see main's --start: a sequence from an earlier campaign
        self.seeds: list[dict] = []  # see main's --seed-file: known sequences, of this length or others
        self.usd_budget: float | None = None  # see main's --usd-budget: the campaign ends when the calls cost this
        self.usd_cap: float | None = None  # see main's --usd-cap: the same, but the agent is not told
        self.spent = 0.0  # USD the agent's calls have cost (API prices, from each call's result event)

    @property
    def best(self) -> tuple[int, str] | None:
        return self.bests.get(self.n) if self.n else None

    @property
    def found(self) -> int | None:
        return self.founds[self.n][0] if self.n in self.founds else None

    @property
    def job_n(self) -> int | tuple[int, int]:
        return self.n or (self.lengths[0], self.lengths[-1])

    @property
    def local(self) -> bool:
        return isinstance(self.executor, trillium.Local)

    def front(self) -> tuple[list[dict], dict]:
        """A frontier campaign's table, one row per length (the best public sequence, if any, and the jobs' best),
        and its counts."""
        rows = []
        for n in self.lengths:
            ref, own = self.refs.get(n), self.founds.get(n)
            rows.append({
                "n": n, "public_energy": ref and ref["energy"],
                "public_merit_factor": ref and round(merit_factor(n, ref["energy"]), 4),
                "your_energy": own and own[0], "your_merit_factor": own and round(merit_factor(n, own[0]), 4),
                "gain": ref["energy"] - own[0] if ref and own else None,
                "your_hex": own and format(int(own[1], 2), "x")})
        counts = {"lengths": len(rows), "public": len(self.refs),
                  "beaten": [r["n"] for r in rows if r["gain"] is not None and r["gain"] > 0],
                  "yours": len(self.founds), "yours_without_public": sum(n not in self.refs for n in self.founds)}
        return rows, counts

    # ---- setup ----------------------------------------------------------------------------------
    def prepare(self) -> None:
        for d in (self.workspace, sandbox.home(self.workspace), self.logs):
            if d.exists():
                shutil.rmtree(d)
        self.logs.mkdir(parents=True)
        (self.logs / "workspace.txt").write_text(f"{self.workspace}\n")
        for d in ("work", "agent", "jobs", "results"):
            (self.workspace / d).mkdir(parents=True)
        (self.workspace / "BRIEF.md").write_text(brief(self))
        with open(self.workspace / "results" / "ledger.csv", "w") as f:
            f.write("seconds,job,energy,hex\n" if self.n else "seconds,job,n,energy,hex\n")
        (self.workspace / "decisions.md").write_text("# Decisions\n\n")
        if self.carry:
            shutil.copytree(self.carry / "work", self.workspace / "work", dirs_exist_ok=True)
            prev = self.workspace / "previous"
            for rel in ("decisions.md", "agent", "results", "jobs"):
                if (self.carry / rel).is_dir():
                    shutil.copytree(self.carry / rel, prev / rel)
                elif (self.carry / rel).is_file():
                    prev.mkdir(exist_ok=True)
                    shutil.copy2(self.carry / rel, prev / rel)
        if self.refs:
            self.verify("reference", [r["bits"] for r in self.refs.values()])
        if self.start:
            self.verify("earlier", [self.start["bits"]])
        if self.seeds:
            with open(self.workspace / "results" / "seeds.csv", "w") as f:
                f.write("n,energy,merit_factor,hex,source\n")
                for r in sorted(self.seeds, key=lambda r: (abs(r["n"] - (self.n or 0)), r["n"])):
                    src = r["source"].replace('"', "'")
                    f.write(f'{r["n"]},{r["energy"]},{merit_factor(r["n"], r["energy"]):.4f},{r["hex"]},"{src}"\n')
            self.verify("seed", [r["bits"] for r in self.seeds if r["n"] in self.lengths])

    def restore(self) -> int:
        """Take up a campaign whose harness stopped between calls, from its files: the call log, the job
        summaries, the ledger and status.json. Returns the next call's number."""
        if not (self.workspace / "status.json").is_file() or (self.logs / "end.json").is_file():
            raise SystemExit("--resume: no campaign to take up here (no status.json, or it has ended)")
        calls = [json.loads(line) for line in (self.logs / "calls.jsonl").read_text().splitlines() if line.strip()]
        last = calls[-1]["call"] if calls else 0
        started = sorted(int(d.name) for d in (self.logs / "calls").iterdir() if d.name.isdigit())
        if started and started[-1] > last:
            # A call is logged only after the wait that follows it: one that ended and was carried out (its
            # transcript saved, its decision logged) was stopped during that wait, which is fine.
            n = started[-1]
            carried = (self.logs / "calls" / f"{n:03d}" / "transcript.md").is_file() and \
                f"## Call {n}," in (self.workspace / "decisions.md").read_text()
            if n > last + 1 or not carried:
                raise SystemExit(f"--resume: call {n} was cut off mid-call; stop the harness between calls")
            self.log({"call": n, "note": "harness stopped during this call's wait, then resumed"})
            last = n
        self.spent = sum(c.get("total_cost_usd") or 0 for c in calls)
        status = json.loads((self.workspace / "status.json").read_text())
        first_prompt = self.logs / "calls" / "001" / "prompt.txt"
        self.t0 = first_prompt.stat().st_mtime if first_prompt.is_file() else self.t0
        if status["deadline_unix"] is not None:
            self.paused = max(0.0, status["deadline_unix"] - self.t0 - self.hours * 3600)
        (self.workspace / "BRIEF.md").write_text(brief(self))
        with open(self.workspace / "results" / "ledger.csv") as f:
            for row in csv.DictReader(f):
                n = int(row.get("n") or self.n)
                bits = format(int(row["hex"], 16), f"0{n}b")
                e = int(row["energy"])
                self.seen.add(bits)
                if n not in self.bests or e < self.bests[n][0]:
                    self.bests[n] = (e, bits)
                if row["job"] not in ("reference", "earlier", "seed") and bits not in self.copies \
                        and (n not in self.founds or e < self.founds[n][0]):
                    self.founds[n] = (e, bits)
        now = time.time()
        with open(self.workspace / "results" / "jobs.csv") as f:
            rows = {row["name"]: row for row in csv.DictReader(f)}
        for name in rows:
            local = self.workspace / "jobs" / name
            m = json.loads((local / "summary.json").read_text()) if (local / "summary.json").is_file() else None
            if m is None:  # submitted, never summarized: from jobs.csv
                m = {**rows[name], "command": rows[name]["command"], "nodes": int(rows[name]["nodes"]),
                     "minutes_limit": int(rows[name]["minutes_limit"]), "partition": None, "claims_verified": 0,
                     "new_distinct": 0, "invalid_lines": 0, "claimed_energy_wrong": 0, "best_energy": None,
                     "ran_seconds": 0, "queued_seconds": 0}
            job = Job(name, m["command"], m["nodes"], m["minutes_limit"], m["partition"], self.job_n, local,
                      id=m["id"], gpus=m.get("gpus_per_node", 0), claims=m["claims_verified"],
                      new=m["new_distinct"], invalid=m["invalid_lines"], mismatched=m["claimed_energy_wrong"],
                      best=m["best_energy"], cores=m.get("cores", 0), improved=m.get("improved", 0))
            if isinstance(self.executor, trillium.Slurm):
                job.out = f"{self.executor.dir(self, job)}/out"
            claims = local / "out" / "claims.csv"
            job.offset = claims.stat().st_size if claims.is_file() else 0  # already verified when fetched
            ran, queued = m["ran_seconds"], m["queued_seconds"]
            if m["state"] in ("PENDING", "SUBMITTED", "CONFIGURING", "RUNNING", "COMPLETING"):
                job.state = m["state"]
                job.started = now - ran if m["state"] != "PENDING" and m["state"] != "SUBMITTED" else None
                job.submitted = (job.started or now) - queued
            else:
                job.state = "ENDED:" + m["state"]
                job.ended = now
                job.started = now - ran
                job.submitted = job.started - queued
            self.jobs.append(job)
        self.write_status()
        print(f"resumed at call {last + 1}: {len(self.jobs)} jobs ({sum(j.active for j in self.jobs)} active), "
              f"best {self.best and self.best[0]}, {len(self.founds)} lengths found, {self.left() / 3600:.2f} h left",
              flush=True)
        return last + 1

    # ---- time -----------------------------------------------------------------------------------
    @property
    def deadline(self) -> float:
        return self.t0 + self.hours * 3600 + self.paused

    def left(self) -> float:
        return self.deadline - time.time()

    def seconds(self) -> float:
        """Campaign time: wall-clock since the start, less time spent only waiting on the queue."""
        return time.time() - self.t0 - self.paused

    # ---- the loop -------------------------------------------------------------------------------
    def run(self, resume: bool = False) -> str:
        self.t0 = time.time()
        self.executor.check()
        if resume:
            first = self.restore()
            feedback = ["The harness was restarted by the operator, with updated code; your jobs kept running. "
                        "Read BRIEF.md again: what it says about this machine and its limits may have changed."]
            feedback += [self.resume_note] if self.resume_note else []
        else:
            self.prepare()
            first, feedback = 1, []
        idle = 0
        for number in range(first, self.max_calls + 1):
            if (reason := self.done()) is not None:
                return self.finish(reason)
            for name in ("request.json", "decision.md"):
                (self.workspace / "agent" / name).unlink(missing_ok=True)
            entry = {"call": number, **self.call(number, self.prompt(number, feedback))}
            request, feedback = self.carry_out(number)
            entry |= {"request": request, "feedback": feedback}
            if request.get("stop") and self.usd_budget is None and self.n:
                self.log(entry)
                return self.finish("stopped by the agent", cancel=True)
            if request.get("stop"):
                feedback.append("stop refused: this campaign ends only when its "
                                + ("USD budget is spent." if self.usd_budget is not None else "time is up."))
            if any(j.active for j in self.jobs):
                idle = 0
                feedback += self.wait(request.get("wake") or {})
            else:
                idle += 1
            entry["best"] = self.best[0] if self.best else None
            self.log(entry)
            if idle >= MAX_IDLE and self.usd_budget is None:
                return self.finish("idle")
        return self.finish("calls", cancel=True)

    def log(self, entry: dict) -> None:
        with open(self.logs / "calls.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")

    def done(self) -> str | None:
        if self.usd_budget is not None and self.spent >= self.usd_budget - 0.01:
            return "budget"
        if self.usd_cap is not None and self.spent >= self.usd_cap - 0.01:
            return "usd cap"
        if self.stop_at_target and self.target is not None and self.found is not None and self.found <= self.target:
            return "target"
        if self.left() <= 0:
            return "time"
        return None

    def prompt(self, number: int, feedback: list[str]) -> str:
        now = time.time()
        rows = sorted(self.jobs, key=lambda j: (not j.active, -j.submitted))[:15]
        jobs = ""
        if rows:
            jobs = "- Jobs (newest first; all are in results/jobs.csv):\n" + "".join(
                f"  - {j.name}: {j.state.removeprefix('ENDED:')}, "
                + (f"{j.cores} cores" if self.local else f"{j.nodes} node(s)") + f", {j.minutes} min limit, "
                f"{j.claims} claims, {j.new} new, "
                + (f"best {j.best}" if self.n else f"lowered your best at a length {j.improved} times") + "\n"
                for j in rows)
        notes = "".join(f"- {line}\n" for line in feedback)
        if self.n:
            progress = (f"Best verified energy: {self.best[0] if self.best else 'none'}"
                        + (f" (target: E <= {self.target})" if self.target is not None else "")
                        + f"; best found by your jobs: {self.found if self.found is not None else 'none'}. "
                          f"Verified distinct sequences: {len(self.seen)}.")
        else:
            _, f = self.front()
            progress = (f"Front (results/front.csv): your sequences beat the best public sequence at {len(f['beaten'])} "
                        f"of the {f['public']} lengths that have one; you have sequences at {f['yours']} of the "
                        f"{f['lengths']} lengths" + (f" ({f['yours_without_public']} with no public sequence)"
                                                     if f['public'] < f['lengths'] else "") + ". Verified "
                        f"distinct sequences: {len(self.seen)}.")
        return PROMPT.format(
            title=f"N = {self.n}" if self.n else f"every N from {self.lengths[0]} to {self.lengths[-1]}",
            call=number, now=datetime.now().isoformat(timespec="seconds"), clock=self.clock(),
            compute=self.compute(now), progress=progress, jobs=jobs,
            feedback=("Since your last call:\n" + notes) if notes else "")

    def compute(self, now: float) -> str:
        """The prompt's line on compute: node-hours (when limited, or on a cluster) and this machine's cores."""
        parts = []
        if self.node_budget != INF or not self.local:
            parts.append(f"Node-hours: {self.committed(now):.2f}"
                         + (f" of {self.node_budget:g}" if self.node_budget != INF else "") + " committed"
                         + (f"; GPU-hours: {self.gpu_hours(now):.2f} of {self.gpu_budget:g} committed"
                            if self.gpu_budget is not None else "")
                         + ("" if self.local else f"; at most {self.max_nodes} nodes at once") + ".")
        if self.local:
            parts.append(f"Cores: {sum(j.cores for j in self.jobs if j.active)} of {self.executor.cores} in use "
                         f"by your jobs.")
        return " ".join(parts)

    def clock(self) -> str:
        """The prompt's line on what is left: time, money, or both."""
        parts = []
        if self.hours != float("inf"):
            parts.append(f"{self.left() / 60:.1f} minutes of the campaign remain (it ends at unix time "
                         f"{self.deadline:.0f}).")
        if self.usd_budget is not None:
            parts.append(f"Your calls have cost ${self.spent:.2f} of the ${self.usd_budget:g} budget "
                         f"(${self.usd_budget - self.spent:.2f} left); the campaign ends when it is spent.")
        return " ".join(parts)

    def call(self, number: int, prompt: str) -> dict:
        """One agent call, cut off at the call timeout or the deadline. Returns its final event's report."""
        logs = self.logs / "calls" / f"{number:03d}"
        logs.mkdir(parents=True)
        (logs / "prompt.txt").write_text(prompt)
        command, env = agent_command(self.agent, self.model, self.effort, tools=TOOLS + WEB_TOOLS,
                                     billing=self.billing,
                                     max_usd=self.usd_left())
        if self.agent == "fake":
            command = [sys.executable, "-m", "aobench.labs.fake"]
        else:
            command, env = sandbox.sandboxed(self.workspace, command, env, gpu=True)
        t0 = time.time()
        with open(logs / "events.jsonl", "w") as events, open(logs / "stderr.log", "w") as errors:
            process = subprocess.Popen(command, cwd=self.workspace, env=env, stdin=subprocess.PIPE,
                                       stdout=events, stderr=errors, text=True)
            try:
                process.communicate(prompt, timeout=max(1.0, min(self.call_timeout, self.left())))
                code = process.returncode
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                code = "timeout"
        for name in ("request.json", "decision.md", "context.md"):
            src = self.workspace / "agent" / name
            if src.is_file():
                shutil.copyfile(src, logs / name)
        log = transcript(logs / "events.jsonl", prompt)
        (logs / "transcript.md").write_text(log)
        with open(self.logs / "transcript.md", "a") as f:
            f.write(f"# Call {number}\n\n{log}\n")
        report = {"exit": code, "seconds": round(time.time() - t0, 1), **final_event(logs / "events.jsonl")}
        self.spend(number, report)
        return report

    def usd_left(self) -> float | None:
        """What the calls may still cost, under --usd-budget or --usd-cap; None: no limit."""
        limits = [x for x in (self.usd_budget, self.usd_cap) if x is not None]
        return min(limits) - self.spent if limits else None

    def spend(self, number: int, report: dict) -> None:
        """Add the call's cost to the total, and a row to spend.csv: in the logs, and in the workspace too when
        the agent is told its budget."""
        cost = report.get("total_cost_usd") or 0.0
        self.spent += cost
        row = (f"{number},{datetime.now().isoformat(timespec='seconds')},{report['seconds']},"
               f"{report.get('num_turns') or ''},{cost:.4f},{self.spent:.4f}\n")
        for path in [self.logs / "spend.csv"] + ([self.workspace / "results" / "spend.csv"]
                                                 if self.usd_budget is not None else []):
            if not path.is_file():
                path.write_text("call,ended,seconds,turns,usd,usd_total\n")
            with open(path, "a") as f:
                f.write(row)

    # ---- requests -------------------------------------------------------------------------------
    def carry_out(self, number: int) -> tuple[dict, list[str]]:
        """Read agent/request.json, cancel and submit what it asks within the limits. Returns it and the
        feedback for the next prompt."""
        path = self.workspace / "agent" / "request.json"
        decision = self.workspace / "agent" / "decision.md"
        feedback = []
        try:
            request = json.loads(path.read_text())
            if not isinstance(request, dict):
                raise ValueError("it is not a JSON object")
        except (OSError, ValueError) as e:
            request = {}
            feedback.append(f"No usable agent/request.json ({e}); nothing was submitted.")
        if self.left() <= 0:
            return request, ["The campaign's time ran out during your call."]
        cancelled = []
        for name in request.get("cancel") or []:
            job = next((j for j in self.jobs if j.name == name and j.active), None)
            if job is None:
                feedback.append(f"cancel {name!r}: no such active job.")
            else:
                self.executor.cancel(job)
                cancelled.append(job)
                feedback.append(f"cancel {name!r}: sent.")
        if cancelled and request.get("submit"):
            feedback += self.settle(cancelled)  # free their nodes before the submissions are checked
        for spec in request.get("submit") or []:
            try:
                job = self.check_job(spec, number)
                job.id, job.submitted = self.executor.submit(self, job), time.time()
                self.jobs.append(job)
                feedback.append(f"submitted {job.name} (job {job.id}): {job.nodes} node(s), {job.minutes} min.")
            except ValueError as e:
                feedback.append(f"submit {spec.get('name') if isinstance(spec, dict) else spec!r} refused: {e}")
        text = decision.read_text() if decision.is_file() else "(no decision.md)"
        with open(self.workspace / "decisions.md", "a") as f:
            f.write(f"## Call {number}, {datetime.now().isoformat(timespec='seconds')}\n\n{text.strip()}\n\n"
                    f"Request: `{json.dumps(request)}`\n\nOutcome: {' '.join(feedback) or 'nothing to do.'}\n\n")
        self.write_status()
        return request, feedback

    def settle(self, jobs: list, limit: float = 180) -> list[str]:
        """Wait (at most `limit` seconds) for cancelled jobs to end, collecting their last claims."""
        feedback, t_end = [], time.time() + limit
        while any(j.active for j in jobs) and time.time() < t_end:
            time.sleep(self.executor.poll_seconds)
            active = [j for j in jobs if j.active]
            states = self.executor.poll(active)
            for j in active:
                j.state = states.get(j.id, j.state)
                if not j.active:
                    j.ended = time.time()
                    j.started = j.started or j.ended  # never seen running: it used next to nothing
                    self.collect(j)
                    feedback.append(self.ended(j))
        return feedback

    def ended(self, j: Job) -> str:
        return (f"{j.name} ended ({j.state.removeprefix('ENDED:')}): {j.claims} claims, {j.new} new, "
                + (f"best {j.best}." if self.n else f"lowered your best at a length {j.improved} times."))

    def check_job(self, spec, number: int) -> Job:
        if not isinstance(spec, dict):
            raise ValueError("each submission is an object")
        name, command = spec.get("name"), spec.get("command")
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise ValueError("name: 1-40 letters, digits, - or _")
        name = f"{number:03d}-{name}"
        if any(j.name == name for j in self.jobs):
            raise ValueError("a job of this call already has that name")
        if not isinstance(command, str) or not command.strip() or len(command) > 4000:
            raise ValueError("command: a shell command, at most 4000 characters")
        nodes, minutes = spec.get("nodes", 1), spec.get("minutes")
        if not isinstance(nodes, int) or nodes < 1:
            raise ValueError("nodes: a positive integer")
        cores = 0
        if self.local:  # one node, shared: jobs run at once while their cores fit
            if nodes != 1:
                raise ValueError("this machine is one node")
            free = self.executor.cores - sum(j.cores for j in self.jobs if j.active)
            cores = spec.get("cores", free)
            if not isinstance(cores, int) or cores < 1:
                raise ValueError("cores: a positive integer")
            if cores > free:
                raise ValueError(f"{free} of this machine's {self.executor.cores} cores are free")
        else:
            busy = sum(j.nodes for j in self.jobs if j.active)
            if busy + nodes > self.max_nodes:
                raise ValueError(f"{busy} node(s) are in use or queued, and at most {self.max_nodes} are allowed "
                                 "at once")
        if not isinstance(minutes, (int, float)) or minutes <= 0:
            raise ValueError("minutes: a positive number")
        minutes = int(min(minutes, trillium.MAX_JOB_MINUTES, max(1, self.left() / 60)))  # left() may be inf
        if self.committed(time.time()) + nodes * minutes / 60 > self.node_budget + 1e-9:
            raise ValueError(f"it would commit {nodes * minutes / 60:.2f} node-hours, and "
                             f"{self.node_budget - self.committed(time.time()):.2f} are left")
        partition = spec.get("partition") or (self.executor.partitions[0] if self.executor.partitions else None)
        if partition and partition not in self.executor.partitions:
            raise ValueError(f"partition: one of {self.executor.partitions}")
        gpus = self.executor.gpus(partition)
        cap = trillium.GPU_MINUTES.get(partition)
        if cap and gpus and nodes * gpus * minutes > cap:
            raise ValueError(f"{partition} takes at most {cap} GPU-minutes per job ({cap // (nodes * gpus)} min on "
                             f"{nodes} node(s)); a longer job would be accepted by Slurm but never start")
        if self.gpu_budget is not None and gpus:
            want, left = nodes * gpus * minutes / 60, self.gpu_budget - self.gpu_hours(time.time())
            if want > left + 1e-9:
                raise ValueError(f"it would commit {want:.2f} GPU-hours ({nodes} node(s) x {gpus} GPUs x "
                                 f"{minutes} min), and {left:.2f} are left")
        local = self.workspace / "jobs" / name
        local.mkdir(parents=True, exist_ok=True)  # exists if Slurm refused this name's earlier submission
        return Job(name, command, nodes, minutes, partition, self.job_n, local, gpus=gpus, cores=cores)

    def committed(self, now: float) -> float:
        return sum(j.node_hours(now) for j in self.jobs)

    def gpu_hours(self, now: float) -> float:
        return sum(j.node_hours(now) * j.gpus for j in self.jobs)

    # ---- waiting --------------------------------------------------------------------------------
    def wait(self, wake: dict) -> list[str]:
        """Watch the jobs until the wake condition: `on` any (a job ends, the default), all (every active job
        ends), improve (a job ends or the best verified energy goes down) or time; or `max_minutes` pass; or
        the target is reached; or the deadline. Running jobs' claims are read every few minutes all along, so
        an improvement or the target is seen while the jobs run, not only when they end."""
        on = wake.get("on") if wake.get("on") in ("any", "all", "improve", "time") else "any"
        start_best, start_founds, start_gains = self.found, dict(self.founds), self.gains
        start_beaten = len(self.front()[1]["beaten"]) if not self.n else 0
        every = min(COLLECT_SECONDS, 20 * self.executor.poll_seconds)
        collected = time.time()
        cap = wake.get("max_minutes")
        cap = cap if isinstance(cap, (int, float)) and cap > 0 else None
        until = time.time() + cap * 60 if cap else float("inf")
        feedback, ended, last, now = [], False, time.time(), time.time()
        while True:
            time.sleep(self.executor.poll_seconds)
            now = time.time()
            active = [j for j in self.jobs if j.active]
            states = self.executor.poll(active) if active else {}
            for j in active:
                state = states.get(j.id, j.state)
                if state == "RUNNING" and j.started is None:
                    j.started = now
                j.state = state
                if state.startswith("ENDED"):
                    j.started = j.started or last  # it ran between two polls
                    j.ended, ended = now, True
                    self.collect(j)
                    feedback.append(self.ended(j))
            still = [j for j in self.jobs if j.active]
            if now - collected >= every:  # read running jobs' claims so far
                for j in still:
                    if j.state == "RUNNING":
                        self.collect(j)
                collected = now
                self.write_status()
            improved = self.gains > start_gains
            if still and all(j.state == "PENDING" for j in still):
                self.paused += now - last  # only waiting on the queue: the clock stops
            last = now
            if self.left() < -STRAGGLE:
                for j in still:
                    self.executor.cancel(j)
            hit = (self.stop_at_target and self.target is not None and self.found is not None
                   and self.found <= self.target)
            if (not still or (on in ("any", "improve") and ended) or (on == "improve" and improved)
                    or now >= until or hit or (self.left() <= 0 and on != "all")):
                break
        for j in self.jobs:
            if j.active:
                self.collect(j)
        self.write_status()
        if self.n and self.found is not None and (start_best is None or self.found < start_best):
            feedback.append(f"best found by your jobs went from {start_best if start_best is not None else 'none'} "
                            f"to {self.found} while you waited.")
        lowered = [n for n, (e, _) in self.founds.items() if n not in start_founds or e < start_founds[n][0]]
        if not self.n and lowered:
            beaten = len(self.front()[1]["beaten"])
            feedback.append(f"your jobs lowered your best at {len(lowered)} length(s) while you waited; the best public "
                            f"sequence is beaten at {beaten} length(s) (was {start_beaten}).")
        if hit:
            feedback.append("the target was reached.")
        if now >= until:
            feedback.append(f"woken after max_minutes ({cap:g}).")
        return feedback

    def collect(self, job: Job) -> None:
        """Fetch what the job has written so far and verify the new lines of its claims.csv."""
        self.executor.fetch(self, job)
        path = job.local / "out" / "claims.csv"
        if path.is_file():
            with open(path, "rb") as f:
                f.seek(job.offset)
                chunk = f.read()
            complete = chunk[:chunk.rfind(b"\n") + 1]  # a line still being written waits for the next fetch
            job.offset += len(complete)
            sequences, claimed = [], []
            for line in complete.decode(errors="replace").splitlines():
                parts = line.strip().split(",")
                if not parts[0] or parts[0] == "sequence":
                    continue
                if not self.lengths[0] <= len(parts[0]) <= self.lengths[-1] or set(parts[0]) - {"0", "1"}:
                    job.invalid += 1
                    continue
                sequences.append(parts[0])
                claimed.append(parts[1].strip() if len(parts) > 1 else "")
            energies = self.verify(job.name, sequences)
            job.claims += len(sequences)
            job.mismatched += sum(bool(c) and c != str(e) for c, e in zip(claimed, energies))
        self.summarize(job)

    def verify(self, source: str, sequences: list[str]) -> list[int]:
        """Score sequences here, exactly; add the ones not seen before to the ledger."""
        energies, rows = [], []
        job = next((j for j in self.jobs if j.name == source), None)
        for bits in sequences:
            n, e = len(bits), energy(bits)
            energies.append(e)
            if job and (job.best is None or e < job.best):
                job.best = e
            if bits in self.seen:
                continue
            self.seen.add(bits)
            if job:
                job.new += 1
            if n not in self.bests or e < self.bests[n][0]:
                self.bests[n] = (e, bits)
            if job and bits not in self.copies and (n not in self.founds or e < self.founds[n][0]):
                self.founds[n] = (e, bits)
                self.gains += 1
                job.improved += 1
            rows.append(f"{self.seconds():.1f},{source}," + ("" if self.n else f"{n},") + f"{e},{int(bits, 2):x}\n")
        with open(self.workspace / "results" / "ledger.csv", "a") as f:
            f.writelines(rows)
        return energies

    def summarize(self, job: Job) -> None:
        (job.local / "summary.json").write_text(json.dumps({
            "name": job.name, "id": job.id, "state": job.state.removeprefix("ENDED:"), "command": job.command,
            "nodes": job.nodes, "cores": job.cores, "minutes_limit": job.minutes, "partition": job.partition,
            "gpus_per_node": job.gpus, "improved": job.improved,
            "queued_seconds": round((job.started or job.ended or time.time()) - job.submitted, 1),
            "ran_seconds": round((job.ended or time.time()) - job.started, 1) if job.started else 0,
            "claims_verified": job.claims, "new_distinct": job.new, "invalid_lines": job.invalid,
            "claimed_energy_wrong": job.mismatched, "best_energy": job.best}, indent=1))

    def write_status(self) -> None:
        now = time.time()
        with open(self.workspace / "results" / "jobs.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "id", "state", "nodes", "minutes_limit", "claims", "new", "invalid", "best",
                        "command"])
            for j in self.jobs:
                w.writerow([j.name, j.id, j.state.removeprefix("ENDED:"), j.nodes, j.minutes, j.claims, j.new,
                            j.invalid, j.best, j.command])
        best = None
        if self.best:
            e, bits = self.best
            best = {"energy": e, "merit_factor": merit_factor(self.n, e), "hex": format(int(bits, 2), "x"),
                    "bits": bits}
            (self.workspace / "results" / "best.json").write_text(json.dumps(best, indent=1))
        if not self.n:
            rows, counts = self.front()
            with open(self.workspace / "results" / "front.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            best = {"public_beaten": len(counts["beaten"]), "lengths_yours": counts["yours"]}
        money = {"usd_spent": round(self.spent, 4), "usd_budget": self.usd_budget} if self.usd_budget is not None else {}
        (self.workspace / "status.json").write_text(json.dumps({
            "minutes_left": round(self.left() / 60, 1) if self.hours != float("inf") else None,
            "deadline_unix": round(self.deadline) if self.hours != float("inf") else None, **money,
            "node_hours_committed": round(self.committed(now), 3), "node_hours_budget": self.node_budget if self.node_budget != float("inf") else None,
            "gpu_hours_committed": round(self.gpu_hours(now), 3), "gpu_hours_budget": self.gpu_budget,
            "max_nodes": self.max_nodes, **({"best_energy": best and best["energy"], "target": self.target}
                                            if self.n else best),
            "verified_distinct": len(self.seen), "active_jobs": [j.name for j in self.jobs if j.active]}, indent=1))

    # ---- the end --------------------------------------------------------------------------------
    def finish(self, reason: str, cancel: bool = False) -> str:
        active = [j for j in self.jobs if j.active]
        if active:
            if cancel or reason == "target":
                for j in active:
                    self.executor.cancel(j)
            self.wait({"on": "all"})  # each job ends at its own time limit, at the latest
        self.write_status()
        for name in ("ledger.csv", "jobs.csv", "best.json", "front.csv"):
            src = self.workspace / "results" / name
            if src.is_file():
                shutil.copyfile(src, self.logs / name)
        (self.logs / "end.json").write_text(json.dumps({
            "reason": reason, "best": self.best[0] if self.best else None, "target": self.target,
            "reference": self.ref["energy"] if self.ref else None, "verified_distinct": len(self.seen),
            "jobs": len(self.jobs), "node_hours": round(self.committed(time.time()), 3),
            "gpu_hours": round(self.gpu_hours(time.time()), 3), "usd_spent": round(self.spent, 4),
            "hours": round((time.time() - self.t0) / 3600, 3),
            "queue_hours_not_counted": round(self.paused / 3600, 3),
            **({} if self.n else {"front": self.front()[1]})}))
        return reason


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m aobench.labs", description=DOC,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--n", type=int, help="sequence length")
    which.add_argument("--lengths", metavar="LO-HI",
                       help="a frontier campaign: every length from LO to HI at once, against the best public sequences "
                            "in front_refs.csv; the agent cannot stop it")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hours", type=float,
                   help="campaign wall-clock, agent calls included, queue excluded; default 2, or none with --usd-budget")
    p.add_argument("--node-hours", type=float,
                   help="most node-hours the jobs may commit in all; default 24, or none with --usd-budget")
    p.add_argument("--usd-budget", type=float,
                   help="end the campaign when the agent's calls have cost this many USD (API prices, as Claude Code "
                        "reports them; each call is capped at what is left). The agent cannot stop it, and it does "
                        "not end when idle; spend.csv logs every call's cost")
    p.add_argument("--usd-cap", type=float,
                   help="end the campaign when the agent's calls have cost this many USD, like --usd-budget, but the "
                        "agent is not told and the clock and node-hours still apply; logs/spend.csv tracks the cost")
    p.add_argument("--gpu-hours", type=float,
                   help="most GPU-hours the jobs may commit in all (a GPU node-hour is 4 H100- or 8 B200-hours); "
                        "on top of --node-hours")
    p.add_argument("--max-nodes", type=int, default=2, help="most nodes in use or queued at once")
    p.add_argument("--agent", default="claude", choices=["claude", "fake"])
    p.add_argument("--model", default="claude-opus-5-5",
                   help="the agent's model; default claude-opus-5-5 (without it, the subscription picks its own default)")
    p.add_argument("--effort", default="xhigh", help="the agent's reasoning effort (low ... max); default xhigh")
    p.add_argument("--billing", choices=["subscription", "env"], default="subscription",
                   help="who pays for the agent's calls: the claude.ai subscription (a `claude setup-token` token "
                        "in ~/.config/aobench/claude-oauth-token), or the repository's .env (API key or gateway)")
    p.add_argument("--call-timeout", type=float, default=3600, help="seconds per agent call")
    p.add_argument("--max-calls", type=int, default=200, help="most agent calls; none with --usd-budget")
    p.add_argument("--no-reference", action="store_true", help="do not give the best known sequence")
    p.add_argument("--keep-going", action="store_true",
                   help="do not end the campaign at the target: run until the clock, the budget or the agent stops it")
    p.add_argument("--start", metavar="HEX",
                   help="a sequence an earlier campaign found, given to the agent and put in the ledger (hex, 1 is +1)")
    p.add_argument("--start-note", default="an earlier agent campaign on this length",
                   help="where the --start sequence came from, as the brief should say it")
    p.add_argument("--seed-file", type=Path,
                   help="CSV of known sequences (columns n, hex, source; any length) for the agent: re-scored "
                        "here, written to results/seeds.csv, and those of length N put in the ledger (job `seed`). "
                        f"{SEEDS_2026.name} holds the 35 published by Psenicnik et al. 2026 (N 450-573)")
    p.add_argument("--carry", type=Path, metavar="WORKSPACE",
                   help="an earlier campaign's workspace, to carry on from: its work/ is copied into work/, and its "
                        "decisions, agent notes, results and job outputs into previous/")
    p.add_argument("--resume", action="store_true",
                   help="take up this campaign (same --out, --n and --seed) after its harness was stopped between "
                        "calls: its jobs, ledger, clock and budget carry on, and the brief is rewritten")
    p.add_argument("--resume-note", default="", help="with --resume: a note for the agent's next prompt")
    p.add_argument("--slurm", action="store_true", help="run jobs on the cluster (else on this machine)")
    p.add_argument("--cores", type=int, help="cores of this machine the jobs may use (local jobs)")
    trillium.add_arguments(p)
    a = p.parse_args(argv)
    if a.agent == "claude" and not (sandbox.available() and shutil.which("claude")):
        p.error("the claude agent needs its sandbox (bwrap on Linux, sandbox-exec on macOS) and `claude` on PATH")
    if a.agent == "claude" and a.billing == "subscription":
        try:
            subscription_token()
        except RuntimeError as e:
            p.error(str(e))
    executor = trillium.from_args(a) if a.slurm else trillium.Local(a.agent == "claude", a.cores)
    if not a.slurm:
        a.max_nodes = 1
    unlimited = float("inf") if a.usd_budget is not None else None
    a.hours = a.hours if a.hours is not None else unlimited or 2
    a.node_hours = a.node_hours if a.node_hours is not None else unlimited or 24
    if a.usd_budget is not None:
        a.max_calls = 10**6
    if a.lengths:
        m = re.fullmatch(r"(\d+)-(\d+)", a.lengths)
        if not m or int(m.group(1)) >= int(m.group(2)):
            p.error("--lengths: LO-HI, with LO < HI")
        lengths = list(range(int(m.group(1)), int(m.group(2)) + 1))
        if a.start:
            p.error("--start needs --n")
    else:
        lengths = [a.n]
    c = LabsCampaign(lengths, a.seed, a.out, a.agent, a.model, a.effort, a.hours, a.node_hours, a.max_nodes,
                     a.call_timeout, a.max_calls, not a.no_reference, executor)
    c.billing = a.billing
    c.stop_at_target = not a.keep_going
    c.gpu_budget = a.gpu_hours
    c.resume_note = a.resume_note
    c.usd_budget = a.usd_budget
    c.usd_cap = a.usd_cap
    if a.carry:
        if not (a.carry / "work").is_dir():
            p.error(f"--carry: {a.carry} has no work/ folder")
        c.carry = a.carry.resolve()
    if a.start:
        bits = bin(int(a.start, 16))[2:].zfill(a.n)
        if len(bits) != a.n:
            p.error(f"--start has {len(bits)} bits, not {a.n}")
        c.start = {"hex": a.start, "bits": bits, "energy": energy(bits), "source": a.start_note}
    if a.seed_file:
        with open(a.seed_file) as f:
            for r in csv.DictReader(f):
                n = int(r["n"])
                bits = bin(int(r["hex"], 16))[2:].zfill(n)
                if len(bits) != n:
                    p.error(f"--seed-file: a row of length {n} has {len(bits)} bits")
                c.seeds.append({"n": n, "hex": r["hex"].lower(), "bits": bits, "energy": energy(bits),
                                "source": r.get("source") or str(a.seed_file)})
    end = c.logs / "end.json"
    if end.is_file():
        print(f"already ended: {end.read_text()}")
        return
    try:
        reason = c.run(resume=a.resume)
    except trillium.Disconnected as e:
        reason = c.finish(f"disconnected: {e}")
    result = f"best {c.best[0] if c.best else None}" if c.n else \
        f"best public sequence beaten at {len(c.front()[1]['beaten'])} lengths, own sequences at {len(c.founds)}"
    print(f"labs{c.label} seed {a.seed}: {reason}, {result}, {len(c.seen)} verified, {len(c.jobs)} jobs, "
          f"{(time.time() - c.t0) / 60:.1f} min, ${c.spent:.2f}", flush=True)


if __name__ == "__main__":
    main()
