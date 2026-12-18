"""Program search with the skill campaign's structure: an agent proposes code, the harness measures it.

    uv run python benchmark/retrosynthesis/agent_campaign.py --out <run dir> --assets <assets>

Measurements run here by default. With --remote-host, --remote-root and --account they instead go to a
Slurm cluster through run.slurm, one whole node per candidate and one array job per listed block, while
the agent keeps running on this machine: the compute nodes have no internet, so the model calls cannot
happen there.

The loop and record are those of aobench.agent (the skill's harness): a fresh headless `claude -p` in a
sandboxed workspace each call, reading METHOD.md, decisions.md and its own agent/context.md, and writing
agent/proposal.json and agent/decision.md. What differs is the block: a program in work/ plus listed
settings or an optimizer, committed and measured here instead of by aopt. Run it with the root project's
environment (for aobench.agent); measurements run in this project's environment through run_candidate.py.

Layout:

    <out>/protocol.json         model, budget, and hashes of the panel, harness, evaluator and agent files
    <out>/workspaces/<id>/      the agent's workspace (/work in the Linux sandbox)
      METHOD.md PROBLEM.md targets.csv validate.py status.json data.csv decisions.md
      results/<id>.csv blocks/NNN_<label>.{py,json} agent/ work/
    <out>/evals/NNN/            program.py and case-NNN/ (settings.json, evaluation/, exit-code) per block
    <out>/calls.jsonl           one line per agent call: commit, cost, time, measurements
    <out>/calls/NNN/            prompt, event stream, transcript, the agent's outputs
    <out>/transcript.md         every call's reasoning, call after call
    <out>/end.json              why the campaign ended: budget, failures, api or calls
"""

import argparse
import csv
import fcntl
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from aobench.agent import sandbox, skill_python
from aobench.agent.campaign import API_PATIENCE, API_WAIT, API_WAIT_MAX, MAX_FAILURES, Campaign
from aobench.agent.claude import agent_command, final_event, transcript

import validate

HERE = Path(__file__).resolve().parent
FIELDS = ["id", "block", "label", "program", "program_sha256", "settings", "status", "fitness", "solved",
          "search_seconds"]
TARGET_FIELDS = ["target", "solved", "fitness", "nodes", "iterations", "search_seconds", "first_solution_seconds"]
INVALID = 42  # the evaluator's exit code for a program that broke the interface
INVALID_RUN = 3  # invalid measurements in a row that end a block
MAX_ARRAY_INDEX = 1000  # Slurm's MaxArraySize - 1 on Trillium
FINISHED = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
            "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
PROMPT = """You are deciding the next block of a program search campaign. Read `METHOD.md` and follow it. \
{used} of {budget} measurements are used; {remaining} remain. When `"$AOPT_PYTHON" validate.py` accepts your \
proposal, stop: the harness commits the block and measures it, then calls you again.{note}"""
SUGGEST = """import json, runpy, sys
a = json.load(sys.stdin)
p = runpy.run_path(sys.argv[1])["suggest"](a["history"], a["step"])
if not isinstance(p, dict):
    raise SystemExit("suggest must return a settings object")
print(json.dumps(p, allow_nan=False))"""
FAKE_PROGRAM = """def rescore(actions, priors, molecules):
    w = PARAMS.get("w", 0.0)
    return [p * (1 + w * all(in_stock(m) for r in a.reactants for m in r)) for a, p in zip(actions, priors)]
"""
FAKE_OPTIMIZER = """def suggest(history, step):
    return {"w": 100.0 + len(history)}
"""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_spec(indices):
    """Slurm's --array value, consecutive indices folded into ranges.

    A block can hold hundreds of candidates, and sbatch rejects the spelled-out list of their
    indices ("parameter too long") well before MAX_ARRAY_INDEX binds."""
    numbers = sorted(indices)
    if numbers and numbers[-1] > MAX_ARRAY_INDEX:
        raise RuntimeError(f"Case index {numbers[-1]} exceeds the cluster's MaxArraySize-1 "
                           f"({MAX_ARRAY_INDEX}); this block is too large to submit as one array.")
    spans, start, previous = [], None, None
    for number in numbers:
        if start is None or number != previous + 1:
            if start is not None:
                spans.append(f"{start}-{previous}" if previous > start else str(start))
            start = number
        previous = number
    if start is not None:
        spans.append(f"{start}-{previous}" if previous > start else str(start))
    return ",".join(spans)


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class ProgramCampaign:
    def __init__(self, args):
        self.args = args
        self.out = args.out.resolve()
        self.trial = json.loads(args.trial.read_text())
        self.budget = args.budget or self.trial["successful_candidate_budget"]
        with args.targets.open(newline="") as f:
            self.targets = list(csv.DictReader(f))
        self.panel = [t["id"] for t in self.targets]
        # An opaque name: the sandbox's command line, which shows the path, is visible inside it.
        self.workspace = self.out / "workspaces" / hashlib.sha256(str(self.out).encode()).hexdigest()[:16]
        self.sandboxed = args.agent == "claude"
        self.protocol = {
            "agent": args.agent, "model": args.model, "effort": args.effort, "budget": self.budget,
            "trial": {k: v for k, v in self.trial.items() if k not in ("model", "effort")},
            "panel_sha256": digest(args.targets), "harness_sha256": digest(__file__),
            "evaluator_sha256": digest(HERE / "evaluate.py"), "method_sha256": digest(HERE / "METHOD.md"),
            "problem_sha256": digest(HERE / "PROBLEM.md"), "validate_sha256": digest(HERE / "validate.py")}

    # ---- the record ------------------------------------------------------------------------------
    def rows(self):
        with (self.workspace / "data.csv").open(newline="") as f:
            return list(csv.DictReader(f))

    def write_rows(self, rows):
        path = self.workspace / "data.csv"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)

    def used(self):
        return sum(r["status"] == "measured" for r in self.rows())

    def update_status(self):
        measured = [r for r in self.rows() if r["status"] == "measured"]
        best = max(measured, key=lambda r: float(r["fitness"]), default=None)
        save(self.workspace / "status.json", {
            "budget": self.budget, "used": len(measured), "remaining": self.budget - len(measured),
            "best": best and {k: best[k] for k in ("id", "block", "label", "program", "settings", "fitness",
                                                    "solved")}})

    def note(self, text):
        with (self.workspace / "decisions.md").open("a") as f:
            f.write("\n" + text + "\n")

    def blocks(self):
        return [json.loads(p.read_text()) for p in sorted((self.workspace / "blocks").glob("[0-9][0-9][0-9]_*.json"))]

    # ---- setup -----------------------------------------------------------------------------------
    def prepare(self):
        for path in (self.workspace, sandbox.home(self.workspace), self.out / "evals", self.out / "calls"):
            if path.exists():
                shutil.rmtree(path)
        for name in ("calls.jsonl", "transcript.md", "end.json"):
            (self.out / name).unlink(missing_ok=True)
        for name in ("agent", "work", "blocks", "results"):
            (self.workspace / name).mkdir(parents=True)
        shutil.copyfile(HERE / "METHOD.md", self.workspace / "METHOD.md")
        shutil.copyfile(HERE / "validate.py", self.workspace / "validate.py")
        (self.workspace / "PROBLEM.md").write_text((HERE / "PROBLEM.md").read_text().format(
            iterations=self.trial["iterations_per_target"], seconds=self.trial["seconds_per_target"],
            steps=self.trial["maximum_reaction_steps"], targets=len(self.panel), budget=self.budget))
        with (self.workspace / "targets.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "heavy_atoms", "smiles"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.targets)
        (self.workspace / "agent" / "context.md").write_text("")
        (self.workspace / "decisions.md").write_text("# Decisions\n")
        self.write_rows([])
        self.update_status()
        save(self.out / "protocol.json", self.protocol)

    # ---- one agent call --------------------------------------------------------------------------
    def call(self, number, prompt):
        logs = self.out / "calls" / f"{number:03d}"
        logs.mkdir(parents=True)
        (logs / "prompt.txt").write_text(prompt)
        if self.args.agent == "fake":
            self.fake(number)
            info: dict = {"exit": 0}
        else:
            command, env = agent_command("claude", self.args.model, self.args.effort)
            command, env = sandbox.sandboxed(self.workspace, command, env)
            with open(logs / "events.jsonl", "w") as events, open(logs / "stderr.log", "w") as errors:
                process = subprocess.Popen(command, cwd=self.workspace, env=env, stdin=subprocess.PIPE,
                                           stdout=events, stderr=errors, text=True)
                try:
                    process.communicate(prompt, timeout=self.args.call_timeout)
                    code = process.returncode
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    code = "timeout"
            log = transcript(logs / "events.jsonl", prompt)
            (logs / "transcript.md").write_text(log)
            with open(self.out / "transcript.md", "a") as f:
                f.write(f"# Call {number}\n\n{log}\n")
            info = {"exit": code, **final_event(logs / "events.jsonl")}
        for name in ("proposal.json", "decision.md", "context.md"):
            source = self.workspace / "agent" / name
            if source.is_file():
                shutil.copyfile(source, logs / name)
        return info

    def fake(self, number):
        """A scripted stand-in for the agent: alternates listed settings and an optimizer, two points each."""
        used = self.used()
        remaining = self.budget - used
        (self.workspace / "work" / "fake.py").write_text(FAKE_PROGRAM)
        proposal: dict = {"label": f"fake{number}", "program": "work/fake.py"}
        if number % 2:
            proposal["points"] = [{"w": float(number * 10 + i)} for i in range(min(2, remaining))]
        else:
            (self.workspace / "work" / "fake_opt.py").write_text(FAKE_OPTIMIZER)
            proposal.update(script="work/fake_opt.py", n_points=min(2, remaining))
        (self.workspace / "agent" / "proposal.json").write_text(json.dumps(proposal))
        (self.workspace / "agent" / "decision.md").write_text(
            f"**Budget:** {used} used / {self.budget} total; {remaining} remaining.\n"
            "**Rationale:** fake agent.\n**Review:** nothing.\n")
        (self.workspace / "agent" / "context.md").write_text(f"Fake agent; {used} used.\n")

    # ---- commit and measure ----------------------------------------------------------------------
    def commit(self):
        """Record the agent's block as aopt would; raises validate.Invalid with the reason."""
        used = self.used()
        checked = validate.check(self.workspace, self.budget - used)
        number = len(self.blocks()) + 1
        stem = f"{number:03d}_{checked['label']}"
        (self.workspace / "blocks" / f"{stem}.py").write_text(checked["_source"])
        record = {k: v for k, v in checked.items() if not k.startswith("_")}
        record.update(block=number, program_file=f"blocks/{stem}.py", program_sha256=checked["_sha256"],
                      after=used, committed=datetime.now(UTC).isoformat(timespec="seconds"))
        if "_optimizer" in checked:
            (self.workspace / "blocks" / f"{stem}_optimizer.py").write_text(checked["_optimizer"])
            record["script_file"] = f"blocks/{stem}_optimizer.py"
        save(self.workspace / "blocks" / f"{stem}.json", record)
        evals = self.out / "evals" / f"{number:03d}"
        evals.mkdir(parents=True)
        (evals / "program.py").write_text(checked["_source"])
        shown = {k: record[k] for k in ("label", "program", "points", "script", "n_points") if k in record}
        decision = (self.workspace / "agent" / "decision.md").read_text().strip()
        self.note(f"## Block {number} (after {used} of {self.budget} measurements)\n\n{decision}\n\n"
                  f"Proposal: `{json.dumps(shown)}`")
        if "points" in record:
            rows = self.rows()
            for point in record["points"]:
                rows.append(self.new_row(len(rows) + 1, record, point))
            self.write_rows(rows)
        return record

    @staticmethod
    def new_row(number, record, settings):
        return {"id": number, "block": record["block"], "label": record["label"], "program": record["program_file"],
                "program_sha256": record["program_sha256"], "settings": json.dumps(settings, sort_keys=True),
                "status": "pending", "fitness": "", "solved": "", "search_seconds": ""}

    def run_block(self, record):
        """Measure the block's points, asking its optimizer for each in turn. Returns (measured, messages).
        Idempotent: on a resumed campaign it measures what the block still lacks."""
        measured, messages, invalid_run = 0, [], 0
        while True:
            rows = self.rows()
            mine = [r for r in rows if int(r["block"]) == record["block"]]
            place = {r["id"]: i for i, r in enumerate(mine)}
            pending = [r for r in mine if r["status"] == "pending"]
            if pending:
                # A listed block's points are independent, so on the cluster they go as one array job
                # and cost a single candidate's wall time. An optimizer's points stay serial: suggest()
                # needs the previous result.
                batch = pending if self.on_cluster and "script" not in record else pending[:1]
            elif "script" in record and len(mine) < record["n_points"] and self.used() < self.budget:
                point, error = self.suggest(record, len(mine))
                if error:
                    messages.append(f"Block {record['block']} ended after {len(mine)} of {record['n_points']} "
                                    f"measurements: {error}")
                    break
                row = self.new_row(len(rows) + 1, record, point)
                self.write_rows(rows + [row])
                batch, place = [row], {row["id"]: len(mine)}
            else:
                break
            statuses = self.measure(record, [(r, place[r["id"]]) for r in batch])
            measured += statuses.count("measured")
            for status in statuses:
                invalid_run = invalid_run + 1 if status == "invalid" else 0
            if invalid_run >= INVALID_RUN:
                messages.append(f"Block {record['block']} ended early: {INVALID_RUN} invalid measurements in a "
                                f"row. The evaluator's reasons are not shown; check the program against PROBLEM.md.")
                self.cancel(record)
                break
        for message in messages:
            self.note(f"Note: {message}")
        record["done"] = True
        save(self.workspace / "blocks" / f"{record['block']:03d}_{record['label']}.json", record)
        self.update_status()
        return measured, messages

    def cancel(self, record):
        rows = self.rows()
        for r in rows:
            if int(r["block"]) == record["block"] and r["status"] == "pending":
                r["status"] = "cancelled"
        self.write_rows(rows)

    def suggest(self, record, step):
        """The block optimizer's next point, run in the agent's sandbox. Returns (point, error)."""
        history = [{"settings": json.loads(r["settings"]), "status": r["status"],
                    "fitness": float(r["fitness"]) if r["fitness"] else None,
                    "solved": int(r["solved"]) if r["solved"] else None}
                   for r in self.rows()
                   if r["program_sha256"] == record["program_sha256"] and r["status"] in ("measured", "invalid")]
        script = record["script_file"]
        if self.sandboxed:
            python = sandbox.sandboxed(self.workspace, ["true"], {})[1]["AOPT_PYTHON"]
            command, env = sandbox.sandboxed(self.workspace, [python, "-I", "-c", SUGGEST, script], {})
        else:
            command, env = [str(skill_python()), "-I", "-c", SUGGEST, script], {"PATH": "/usr/bin:/bin"}
        try:
            done = subprocess.run(command, check=False, cwd=self.workspace, env=env, input=json.dumps(
                {"history": history, "step": step}), capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return None, "the optimizer took longer than 600 s"
        if done.returncode:
            return None, "the optimizer failed: " + (done.stderr.strip().splitlines() or ["no output"])[-1][:500]
        try:
            point = json.loads(done.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            return None, "the optimizer printed no settings object"
        key = validate.settings_key(record["program_sha256"], point)
        if any(validate.settings_key(record["program_sha256"], h["settings"]) == key for h in history):
            return None, f"the optimizer repeated settings already tried with this program: {json.dumps(point)}"
        return point, None

    def measure(self, record, batch):
        """Measure the given (row, index-in-block) points together. Returns their statuses, in order."""
        cases = []
        for row, index in batch:
            case = self.out / "evals" / f"{record['block']:03d}" / f"case-{index:03d}"
            case.mkdir(parents=True, exist_ok=True)
            save(case / "settings.json", json.loads(row["settings"]))
            cases.append(case)
        codes = self.cluster_evaluate(record, cases) if self.on_cluster else [self.evaluate(c) for c in cases]
        return [self.record_result(record, row, case, code)
                for (row, _), case, code in zip(batch, cases, codes)]

    def record_result(self, record, row, case, code):
        if code == INVALID:
            status, values = "invalid", {}
        elif code:
            raise RuntimeError(f"The evaluator exited {code}; see {case}. Run again to resume.")
        else:
            scores = [json.loads(p.read_text()) for p in sorted((case / "evaluation").glob("target-*.json"))]
            if [s["id"] for s in scores] != self.panel:
                raise RuntimeError(f"Incomplete target results in {case}")
            with (self.workspace / "results" / f"{int(row['id']):04d}.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(TARGET_FIELDS)
                for s in scores:
                    writer.writerow([s["id"], int(s["solved"]), repr(s["fitness"]), s["nodes"], s["iterations"],
                                     round(s["search_seconds"], 3), s["first_solution_seconds"] or ""])
            status = "measured"
            values = {"fitness": repr(sum(s["fitness"] for s in scores) / len(scores)),
                      "solved": sum(bool(s["solved"]) for s in scores),
                      "search_seconds": round(sum(s["search_seconds"] for s in scores), 3)}
        rows = self.rows()
        for r in rows:
            if r["id"] == str(row["id"]):
                r.update(status=status, **values)
        self.write_rows(rows)
        self.update_status()
        print(f"block {record['block']} measurement {row['id']}: {status} {values.get('fitness', '')} "
              f"({self.used()}/{self.budget})", flush=True)
        return status

    def evaluate(self, case):
        """Run the existing single-candidate evaluator in this project's environment."""
        command = [str(self.args.retro_python), str(HERE / "run_candidate.py"), "--case", str(case),
                   "--assets", str(self.args.assets), "--targets", str(self.args.targets),
                   "--trial", str(self.args.trial), "--memory-per-worker-gb", str(self.args.memory_per_worker_gb)]
        if self.args.image:
            command += ["--image", str(self.args.image)]
        with open(case / "run.log", "a") as log:
            subprocess.run(command, cwd=HERE, stdout=log, stderr=log, check=True)
        return int((case / "exit-code").read_text())

    @property
    def on_cluster(self):
        return bool(self.args.remote_host)

    def remote(self, command):
        """Run one command on the cluster over the user's existing multiplexed connection."""
        done = subprocess.run(["ssh", "-o", "BatchMode=yes", self.args.remote_host, command],
                              capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"ssh {self.args.remote_host}: {done.stderr.strip()}")
        return done.stdout.strip()

    def cluster_evaluate(self, record, cases):
        """Evaluate a block's candidates on the cluster, each on its own whole node, as one array job.

        The panel and trial travel with the block, so the measurements stay pinned to this campaign's
        definition rather than to whatever the remote checkout holds."""
        block = cases[0].parent
        shutil.copy(self.args.targets, block / "targets.csv")
        shutil.copy(self.args.trial, block / "trial.json")
        base = f"{self.args.remote_root}/benchmark/runs/retrosynthesis/{self.out.name}"
        remote_block = f"{base}/{block.name}"
        self.remote(f"mkdir -p {shlex.quote(base)}")
        self.sync(f"{block}/", f"{self.args.remote_host}:{remote_block}/")
        indices = array_spec(int(case.name.split("-")[1]) for case in cases)
        job = self.remote(
            f"cd {shlex.quote(self.args.remote_root)}/benchmark/retrosynthesis && "
            f"sbatch --parsable --account={shlex.quote(self.args.account)} --time={self.args.walltime} "
            f"{f'--partition={shlex.quote(self.args.partition)} ' if self.args.partition else ''}"
            f"--array={indices} run.slurm {shlex.quote(remote_block)} "
            f"{shlex.quote(self.args.remote_assets)}").split(";")[0]
        print(f"block {record['block']}: array {job}, {len(cases)} candidate(s), one node each", flush=True)
        states = []
        while not (states and all(state in FINISHED for state in states)):
            time.sleep(self.args.poll_seconds)
            lines = self.remote(f"sacct -j {job} -X --noheader --format=State%30").splitlines()
            states = [line.split()[0] for line in lines if line.strip()]
        self.sync(f"{self.args.remote_host}:{remote_block}/", f"{block}/")
        if any(state != "COMPLETED" for state in states):
            raise RuntimeError(f"Array {job} ended {sorted(set(states))}. Inspect {block} and its logs, "
                               f"then run again to resume.")
        for case in cases:
            if not (case / "exit-code").is_file():
                raise RuntimeError(f"Array {job} returned no exit code for {case.name}")
        return [int((case / "exit-code").read_text()) for case in cases]

    def sync(self, source, destination):
        done = subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", source, destination],
                              capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"rsync {source} -> {destination}: {done.stderr.strip()}")

    # ---- the campaign ----------------------------------------------------------------------------
    def run(self):
        if self.args.fresh or not (self.workspace / "data.csv").is_file():
            self.prepare()
        elif json.loads((self.out / "protocol.json").read_text()) != self.protocol:
            raise SystemExit("This run directory has a different protocol. Choose a new --out, or --fresh.")
        note = ""
        unfinished = [b for b in self.blocks() if not b.get("done")]
        if unfinished:
            _, messages = self.run_block(unfinished[-1])
            note = " The last block ended early: " + " ".join(messages) if messages else ""
        first = len(list((self.out / "calls").glob("[0-9][0-9][0-9]"))) + 1 if (self.out / "calls").is_dir() else 1
        failures, api_down, api_errors = 0, 0.0, 0
        for number in range(first, first + self.args.max_calls):
            remaining = self.budget - self.used()
            if remaining <= 0:
                return self.finish("budget")
            for name in ("proposal.json", "decision.md"):
                (self.workspace / "agent" / name).unlink(missing_ok=True)
            prompt = PROMPT.format(used=self.budget - remaining, budget=self.budget, remaining=remaining, note=note)
            previous_note, started = note, time.time()
            info = self.call(number, prompt)
            entry: dict = {"call": number, **info}
            measured = 0
            try:
                record = self.commit()
            except validate.Invalid as exc:
                entry.update(committed=False, rejected=str(exc))
                note = f" Your previous call produced no block that could be committed: {exc}"
            else:
                measured, messages = self.run_block(record)
                entry.update(committed=True, block=record["block"], messages=messages)
                note = (" The last block ended early: " + " ".join(messages) + " Details are in decisions.md."
                        if messages else "")
            entry.update(measurements=measured, seconds=round(time.time() - started, 1))
            with open(self.out / "calls.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")
            if Campaign.unreached(entry):
                wait = min(API_WAIT * 2 ** api_errors, API_WAIT_MAX)
                if api_down + wait > API_PATIENCE:
                    return self.finish("api")
                time.sleep(wait)
                api_down, api_errors, note = api_down + wait, api_errors + 1, previous_note
                continue
            api_down, api_errors = 0.0, 0
            failures = 0 if measured else failures + 1
            if failures >= MAX_FAILURES:
                return self.finish("failures")
        return self.finish("calls")

    def finish(self, reason):
        save(self.out / "end.json", {"reason": reason, "measurements": self.used(), "budget": self.budget})
        return reason


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path, help="staged assets; not needed with --remote-host")
    parser.add_argument("--targets", type=Path, default=HERE / "training_targets.csv")
    parser.add_argument("--trial", type=Path, default=HERE / "trial.json")
    parser.add_argument("--agent", choices=["claude", "fake"], default="claude")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="xhigh")
    parser.add_argument("--budget", type=int, help="measurements; default: the trial's")
    parser.add_argument("--call-timeout", type=float, default=3600, help="seconds per agent call")
    parser.add_argument("--max-calls", type=int, default=200)
    parser.add_argument("--retro-python", type=Path, default=HERE / ".venv" / "bin" / "python",
                        help="this project's interpreter, which runs the evaluator")
    parser.add_argument("--memory-per-worker-gb", type=float, default=6.0)
    parser.add_argument("--image", type=Path, help="Apptainer image; otherwise bubblewrap")
    parser.add_argument("--remote-host", help="ssh alias of a cluster with a live ControlMaster; "
                                               "with it, blocks are measured there instead of locally")
    parser.add_argument("--remote-root", help="the checkout on the cluster, holding run.slurm")
    parser.add_argument("--remote-assets", help="staged assets on the cluster; "
                                                "default <remote-root>/benchmark/runs/retrosynthesis/assets")
    parser.add_argument("--account", help="Slurm account to charge")
    parser.add_argument("--walltime", default="00:30:00")
    parser.add_argument("--partition", help="Slurm partition, e.g. debug for a test job")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--fresh", action="store_true", help="start again, discarding this run's workspace")
    args = parser.parse_args()
    if args.remote_host and not (args.remote_root and args.account):
        parser.error("--remote-host needs --remote-root and --account")
    if args.remote_host and not args.remote_assets:
        args.remote_assets = f"{args.remote_root}/benchmark/runs/retrosynthesis/assets"
    if not (args.assets or args.remote_host):
        parser.error("--assets is required when measuring locally")
    for name in ("assets", "targets", "trial"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    args.retro_python = args.retro_python.absolute()  # resolving would follow the venv's link out of the venv
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(ProgramCampaign(args).run())


if __name__ == "__main__":
    sys.exit(main())
