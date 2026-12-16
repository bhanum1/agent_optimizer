"""Blockwise program search with Vector Opus and the Edison coverage evaluator."""

import argparse
import ast
import csv
import fcntl
import hashlib
import json
import math
import os
import shlex
import subprocess
import time
from pathlib import Path

import requests

from isolate import evaluate, isolated

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
VECTOR = "https://proxy.vectorinstitute.ai"
IDENTITY = "def rescore(actions, priors, molecules):\n    return list(priors)\n"

CONTRACT = """Run a CheapestLunch program-search trial. You choose one block at a time and receive
its measurements before the next decision. Each evaluated (Python source, settings) pair costs
one evaluation. You can introduce a new algorithm, reuse an earlier one with different weights,
or test a block of settings. Aim for the highest final measured fitness within the remaining budget.
Every candidate is tested on the same training panel. You do not see held-out targets or the
published solution. Each target is an independent AiZynthFinder MCTS search against ZINC
stock using the fixed USPTO models. The identity policy returns its original priors. Your function
rescore(actions, priors, molecules) returns one finite nonnegative number per action, in order,
with at least one positive when actions exist. actions are AiZynthFinder RetroReaction objects
with .mol and .reactants. molecules are TreeMolecule objects. Global in_stock(molecule)
checks stock. Global PARAMS is the settings dictionary for that evaluation. Module state resets
per target. Work only through this scoring interface. No I/O or modifications to the planner.
Fitness averages 1+1/(1+tree_nodes) on solved targets and best state score on unsolved targets.
Each search has a 100-iteration limit, a 600-second cap, and six allowed reaction steps.
Return only one JSON object with these fields: decision (a short experimental hypothesis),
source (a complete Python module with rescore), and either settings (a nonempty list of JSON
objects) or optimizer_source and count. For the latter, write Python defining
suggest(history, step) to return one settings dictionary. history lists measured or invalid
settings for this exact source across all blocks; step is zero-based within this block.
The harness evaluates each point before asking suggest for its next one. You can write e.g.
a scipy optimizer for weights and choose its search bounds and stopping block size (count).
For a parameter-free program use [{}]. Choose the block size up to the remaining budget, and
weigh that choice against what it buys: a new algorithm costs one evaluation to learn something
structural, while tuning weights spends several on a narrower question. The budget is the
binding constraint, so decide how much of it each question deserves.
Each call will see past block measurements and the source and target-level results of selected
previous candidates. Distinct settings within one block share source. All scores come from
executing code. Never assume results that were not measured."""


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load(path):
    if path.is_symlink():
        raise ValueError(f"Unexpected symbolic link at {path}")
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def credentials():
    values = {}
    path = REPO / ".env"
    if path.is_file():
        for line in path.read_text().splitlines():
            name, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and name in {"ANTHROPIC_API_KEY", "VECTOR_API_KEY", "ANTHROPIC_BASE_URL"}:
                values[name] = value.strip().strip("'\u0022")
    values.update({k: os.environ[k] for k in ("ANTHROPIC_API_KEY", "VECTOR_API_KEY", "ANTHROPIC_BASE_URL")
                   if os.environ.get(k)})
    if values.get("ANTHROPIC_BASE_URL", VECTOR).rstrip("/") != VECTOR:
        raise ValueError("Set ANTHROPIC_BASE_URL to the Vector gateway root")
    key = values.get("VECTOR_API_KEY") or values.get("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError("Set VECTOR_API_KEY in the environment or ANTHROPIC_API_KEY in the repo .env")
    return key


def propose(trial, feedback, folder, key):
    payload = {"model": trial["model"], "max_tokens": 32000, "thinking": {"type": "adaptive"},
               "output_config": {"effort": trial["effort"]}, "system": CONTRACT,
               "messages": [{"role": "user", "content": json.dumps(feedback)}]}
    save(folder / "request.json", payload)
    response = requests.post(VECTOR + "/v1/messages", headers={"Authorization": "Bearer " + key,
                             "anthropic-version": "2023-06-01"}, json=payload, timeout=(15, 600),
                             allow_redirects=False)
    receipt = {"http": response.status_code, "timestamp": time.time(),
               "model_requested": trial["model"], "effort_requested": trial["effort"],
               "cost_usd_from_proxy": response.headers.get("x-litellm-response-cost")}
    if response.status_code != 200:
        save(folder / "receipt.json", receipt)
        raise RuntimeError(f"Vector HTTP {response.status_code}. See {folder / 'receipt.json'}")
    message = response.json()
    receipt.update({k: message.get(k) for k in ("model", "stop_reason", "usage", "id")})
    save(folder / "receipt.json", receipt)
    if message.get("stop_reason") != "end_turn" or message.get("model") != trial["model"]:
        raise RuntimeError(f"Vector returned {message.get('stop_reason')} from {message.get('model')}")
    answer = "".join(v["text"] for v in message["content"] if v["type"] == "text").strip()
    (folder / "response.txt").write_text(answer)
    if answer.startswith("```") and answer.endswith("```"):
        answer = "\n".join(answer.splitlines()[1:-1])
    return json.loads(answer)


def check_block(block, remaining):
    if not isinstance(block, dict) or not isinstance(block.get("decision"), str):
        raise ValueError("Missing block decision")
    source = block["source"]
    if not any(isinstance(n, ast.FunctionDef) and n.name == "rescore" for n in ast.parse(source).body):
        raise ValueError("Missing top-level rescore function")
    if "optimizer_source" in block:
        if "settings" in block or type(block.get("count")) is not int or not 1 <= block["count"] <= remaining:
            raise ValueError("Adaptive block needs a valid count and no fixed settings")
        if not any(isinstance(n, ast.FunctionDef) and n.name == "suggest"
                   for n in ast.parse(block["optimizer_source"]).body):
            raise ValueError("Missing top-level suggest function")
        return
    settings = block["settings"]
    if not isinstance(settings, list) or not 1 <= len(settings) <= remaining:
        raise ValueError("Block size exceeds remaining budget or is empty")
    if not all(isinstance(s, dict) for s in settings):
        raise ValueError("Each setting must be an object")
    serialized = [json.dumps(s, sort_keys=True, allow_nan=False) for s in settings]
    if len(set(serialized)) != len(settings):
        raise ValueError("Duplicate settings in a block")


def block_size(spec):
    return spec["count"] if "optimizer_source" in spec else len(spec["settings"])


FINISHED = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
            "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}


def remote(args, command, check=True):
    """Run one command on the cluster over the user's existing multiplexed connection."""
    done = subprocess.run(["ssh", "-o", "BatchMode=yes", args.remote_host, command],
                          capture_output=True, text=True)
    if check and done.returncode != 0:
        raise RuntimeError(f"ssh {args.remote_host}: {done.stderr.strip()}")
    return done.stdout.strip()


def sync(source, destination):
    done = subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", source, destination],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"rsync failed: {done.stderr.strip()}")


def cluster_evaluate(args, block, cases):
    """Evaluate the given candidates of one block, each on its own whole node.

    They are independent once their settings exist, so the block goes as one array job and
    costs a single candidate's wall time however many it holds. An optimizer block instead
    arrives one candidate at a time, because suggest() needs the previous result.
    """
    out_name = block.parent.name
    base = f"{args.remote_root}/benchmark/runs/retrosynthesis/{out_name}"
    remote(args, f"mkdir -p {shlex.quote(base)}")
    sync(str(block) + "/", f"{args.remote_host}:{base}/{block.name}/")

    assets = f"{args.remote_root}/benchmark/runs/retrosynthesis/assets"
    indices = ",".join(str(int(case.name.split("-")[1])) for case in cases)
    submit = (f"cd {shlex.quote(args.remote_root)}/benchmark/retrosynthesis && "
              f"sbatch --parsable --account={shlex.quote(args.account)} --time={args.walltime} "
              f"--array={indices} "
              f"run.slurm {shlex.quote(base + '/' + block.name)} {shlex.quote(assets)}")
    job = remote(args, submit).split(";")[0]
    print(f"{block.name}: array {job}, {len(cases)} candidate(s), one node each", flush=True)

    states = []
    while not (states and all(s in FINISHED for s in states)):
        time.sleep(args.poll_seconds)
        lines = remote(args, f"sacct -j {job} -X --noheader --format=State%30").splitlines()
        states = [line.split()[0] for line in lines if line.strip()]
    sync(f"{args.remote_host}:{base}/{block.name}/", str(block) + "/")
    if any(s != "COMPLETED" for s in states):
        raise RuntimeError(f"Array {job} ended {sorted(set(states))}. Inspect {block} and its logs.")

    codes = []
    for case in cases:
        path = case / "exit-code"
        if not path.is_file():
            raise RuntimeError(f"Array {job} returned no exit code for {case.name}")
        codes.append(int(path.read_text().strip()))
    return codes


def history(blocks):
    results = []
    for block in blocks:
        spec = load(block / "block.json")
        for i in range(block_size(spec)):
            folder = block / f"case-{i:03d}"
            result = folder / "result.json"
            if result.is_file():
                results.append({"name": str(folder.relative_to(block.parent)), "settings": load(folder / "settings.json") if (folder / "settings.json").exists() else None,
                                "decision": spec["decision"], **load(result)})
    return results


def feedback(out, rows, budget):
    valid = [r for r in rows if r["status"] == "complete"]
    selected = {r["name"] for r in sorted(valid, key=lambda r: r["fitness"], reverse=True)[:2] + rows[-1:]}
    examples = []
    for name in sorted(selected):
        folder = out / name
        targets = [load(p) for p in sorted((folder / "evaluation").glob("target-*.json"))]
        examples.append({"name": name, "source": (folder.parent / "program.py").read_text(),
                         "targets": [{k: v[k] for k in ("id", "fitness", "solved")} for v in targets]})
    return {"budget": budget, "remaining": budget - len(valid), "starting_source": IDENTITY,
            "coverage_history": rows, "examples": examples}


def run(args, trial, panel):
    out = args.out.resolve()
    protocol = {"trial": trial, "panel_sha256": digest(args.targets), "controller_sha256": digest(Path(__file__)),
                "evaluator_sha256": digest(HERE / "evaluate.py")}
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and load(protocol_path) != protocol:
        raise ValueError("Existing campaign has a different protocol. Choose a new output directory.")
    save(protocol_path, protocol)
    budget = trial["successful_candidate_budget"]
    previous_attempts = None
    while True:
        blocks = sorted(out.glob("block-[0-9][0-9][0-9][0-9][0-9]"))
        rows = history([b for b in blocks if (b / "block.json").is_file()])
        completed = sum(r["status"] == "complete" for r in rows)
        best = max((r for r in rows if r["status"] == "complete"), key=lambda r: r["fitness"], default=None)
        save(out / "status.json", {"completed": completed, "budget": budget, "best": best,
                                   "rejected_candidates": len(rows) - completed})
        if completed >= budget:
            return
        if previous_attempts is None:
            previous_attempts = len(rows)
        if len(rows) - previous_attempts >= 3 and all(r["status"] == "invalid" for r in rows[-3:]):
            raise RuntimeError("Three successive invalid candidates. Inspect their evaluator logs before spending more.")
        if blocks and not (blocks[-1] / "block.json").exists():
            raise RuntimeError(f"Incomplete model call at {blocks[-1]}. Inspect its receipt before retrying.")
        block = blocks[-1] if blocks else None
        if block is None or (block / "done").exists():
            key = credentials()
            block = out / f"block-{len(blocks) + 1:05d}"
            block.mkdir()
            spec = propose(trial, feedback(out, rows, budget), block, key)
            check_block(spec, budget - completed)
            save(block / "block.json", spec)
        spec = load(block / "block.json")
        source_file = block / "program.py"
        source_file.write_text(spec["source"])
        if args.executor == "slurm" and "settings" in spec:
            batch = []
            for index, setting in enumerate(spec["settings"]):
                case = block / f"case-{index:03d}"
                case.mkdir(exist_ok=True)
                if (case / "result.json").exists():
                    continue
                if not (case / "settings.json").exists():
                    save(case / "settings.json", setting)
                batch.append(case)
            if batch:
                cluster_evaluate(args, block, batch)
        for index in range(block_size(spec)):
            case = block / f"case-{index:03d}"
            case.mkdir(exist_ok=True)
            if (case / "result.json").exists():
                continue
            settings = case / "settings.json"
            if not settings.exists():
                if "optimizer_source" in spec:
                    optimizer = block / "optimizer.py"
                    optimizer.write_text(spec["optimizer_source"])
                    earlier = history(sorted(out.glob("block-[0-9][0-9][0-9][0-9][0-9]")))
                    related = [r for r in earlier if (out / r["name"]).parent.joinpath("program.py").read_text()
                               == spec["source"] and r["settings"] is not None]
                    inputs = case / "optimizer-input.json"
                    save(inputs, {"history": related, "step": index})
                    mounts = [(HERE / "suggest.py", "/app/evaluate.py"), (optimizer, "/app/rescorer.py"),
                              (inputs, "/app/settings.json")]
                    opt_out = case / "proposal"
                    code = isolated(mounts, opt_out, ["/app/evaluate.py"], args.image)
                    if code == 42:
                        save(case / "result.json", {"status": "invalid", "error": "Optimizer failed"})
                        continue
                    if code != 0:
                        raise RuntimeError(f"Optimizer sandbox exited {code}. See {case / 'evaluator.log'}")
                    setting = load(opt_out / "point.json")
                    if not isinstance(setting, dict):
                        raise ValueError("Optimizer must return a settings dictionary")
                else:
                    setting = spec["settings"][index]
                save(settings, setting)
            evaluation = case / "evaluation"
            if args.executor == "slurm":
                if not (case / "exit-code").is_file():
                    cluster_evaluate(args, block, [case])
                code = int((case / "exit-code").read_text().strip())
            else:
                code = evaluate(args.assets, source_file, settings, evaluation, args.targets,
                                args.trial, args.workers, args.image)
            if code == 42:
                result = {"status": "invalid", "error": "Candidate failed the evaluator contract"}
            elif code != 0:
                raise RuntimeError(f"Evaluator exited {code}. See {case / 'evaluator.log'}. Re-submit to resume.")
            else:
                scores = [load(p) for p in sorted(evaluation.glob("target-*.json"))]
                if [s["id"] for s in scores] != panel or not all(math.isfinite(s["fitness"]) for s in scores):
                    raise ValueError("Incomplete target results")
                result = {"status": "complete", "fitness": sum(s["fitness"] for s in scores)/len(scores),
                          "solved": sum(s["solved"] for s in scores),
                          "search_seconds": sum(s["search_seconds"] for s in scores)}
                completed += 1
            save(case / "result.json", result)
            print(f"{case.name} {result['status']} ({completed}/{budget})", flush=True)
        (block / "done").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--image", type=Path, help="Apptainer image; otherwise use Linux bubblewrap")
    parser.add_argument("--targets", type=Path, default=HERE / "training_targets.csv")
    parser.add_argument("--trial", type=Path, default=HERE / "trial.json")
    parser.add_argument("--executor", choices=["local", "slurm"], default="local",
                        help="slurm runs each block as one whole-node job on a remote cluster")
    parser.add_argument("--remote-host", help="ssh alias with a live ControlMaster")
    parser.add_argument("--remote-root", help="checkout on the cluster, holding the staged assets")
    parser.add_argument("--account", help="Slurm account to charge")
    parser.add_argument("--walltime", default="00:30:00")
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    if args.executor == "slurm" and not (args.remote_host and args.remote_root and args.account):
        parser.error("--executor slurm needs --remote-host, --remote-root and --account")
    trial = load(args.trial)
    with args.targets.open() as f:
        panel = [r["id"] for r in csv.DictReader(f)]
    if (len(panel) != trial["targets_per_candidate"] or len(set(panel)) != len(panel)
            or not all(panel) or args.workers < 1 or trial["successful_candidate_budget"] < 1):
        parser.error("Invalid training panel size, workers, or budget")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, trial, panel)


if __name__ == "__main__":
    main()
