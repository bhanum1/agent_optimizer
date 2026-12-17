"""Check agent/proposal.json and agent/decision.md exactly as the harness will when it commits the block.

Copied into the campaign workspace, where the agent runs it; the harness imports the same check.
"""

import ast
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

LABEL = re.compile(r"[a-z][a-z0-9_]{0,39}")


class Invalid(ValueError):
    pass


def settings_key(program_sha256, settings):
    return program_sha256 + ":" + json.dumps(settings, sort_keys=True, allow_nan=False)


def defines(path, name):
    try:
        tree = ast.parse(path.read_text(), filename=str(path))
    except SyntaxError as exc:
        raise Invalid(f"{path.name} does not parse: {exc}") from exc
    if not any(isinstance(n, ast.FunctionDef) and n.name == name for n in tree.body):
        raise Invalid(f"{path.name} defines no top-level {name}()")


def work_file(root, value, field):
    if not isinstance(value, str) or not value.startswith("work/") or not value.endswith(".py"):
        raise Invalid(f"{field} must be a .py file in work/, e.g. work/name.py")
    path = (root / value).resolve()
    if not path.is_file() or (root / "work").resolve() not in path.parents:
        raise Invalid(f"{field} {value} is not a file in work/")
    return path


def finite(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and finite(v) for k, v in value.items())
    if isinstance(value, list):
        return all(finite(v) for v in value)
    return value is None or isinstance(value, (str, int, bool))


def check(root, remaining):
    """The validated proposal, with the program's text and hash; raises Invalid with the reason."""
    root = Path(root)
    path = root / "agent" / "proposal.json"
    if not path.is_file():
        raise Invalid("agent/proposal.json is missing")
    try:
        proposal = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise Invalid(f"agent/proposal.json is not JSON: {exc}") from exc
    if not isinstance(proposal, dict):
        raise Invalid("agent/proposal.json must be an object")
    decision = root / "agent" / "decision.md"
    if not decision.is_file() or not decision.read_text().strip():
        raise Invalid("agent/decision.md is missing or empty")
    if not isinstance(proposal.get("label"), str) or not LABEL.fullmatch(proposal["label"]):
        raise Invalid("label must match [a-z][a-z0-9_]{0,39}")
    listed, adaptive = "points" in proposal, "script" in proposal
    allowed = {"label", "program"} | ({"points"} if listed else {"script", "n_points"})
    if listed == adaptive:
        raise Invalid("give either points, or script and n_points")
    if set(proposal) - allowed:
        raise Invalid(f"unexpected fields: {sorted(set(proposal) - allowed)}")
    program = work_file(root, proposal.get("program"), "program")
    defines(program, "rescore")
    source = program.read_text()
    sha = hashlib.sha256(source.encode()).hexdigest()
    checked = {**proposal, "_source": source, "_sha256": sha}
    if adaptive:
        script = work_file(root, proposal["script"], "script")
        defines(script, "suggest")
        n = proposal.get("n_points")
        if type(n) is not int or not 1 <= n <= remaining:
            raise Invalid(f"n_points must be an integer from 1 to the {remaining} remaining")
        checked["_optimizer"] = script.read_text()
        return checked
    points = proposal["points"]
    if not isinstance(points, list) or not 1 <= len(points) <= remaining:
        raise Invalid(f"points must list 1 to {remaining} settings objects")
    if not all(isinstance(p, dict) and finite(p) for p in points):
        raise Invalid("each point must be a JSON object of finite values")
    keys = [settings_key(sha, p) for p in points]
    if len(set(keys)) != len(keys):
        raise Invalid("points repeat a settings object")
    measured = set()
    data = root / "data.csv"
    if data.is_file():
        with data.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["status"] == "measured":
                    measured.add(settings_key(row["program_sha256"], json.loads(row["settings"])))
    repeated = [p for p, k in zip(points, keys) if k in measured]
    if repeated:
        raise Invalid(f"already measured with this exact program: {json.dumps(repeated)}")
    return checked


def remaining_budget(root):
    status = json.loads((Path(root) / "status.json").read_text())
    return status["budget"] - status["used"]


def main():
    root = Path(__file__).resolve().parent
    try:
        proposal = check(root, remaining_budget(root))
    except Invalid as exc:
        print(f"Invalid: {exc}")
        return 1
    size = len(proposal["points"]) if "points" in proposal else proposal["n_points"]
    print(f"Valid: block '{proposal['label']}', {size} measurement(s) of {proposal['program']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
