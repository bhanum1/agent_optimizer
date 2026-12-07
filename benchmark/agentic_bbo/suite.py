"""Our six BBOB tasks as AgenticBBO-Bench tasks, so their agent and baselines run on our suite.

Runs in AgenticBBO-Bench's environment (`external/agentic-bbo`), with `benchmark/src` on the
path for `aobench.tasks` and `ioh` added by `uv run --with`. See README.md.

Protocol: their shared initial design (a scrambled Sobol design of 2d points, seeded by the run
seed), then the rest of our task's budget as new evaluations, so the total matches our budget.
The task is evaluated by `aobench.tasks.BBOBTask` itself: the same instance (seed + 1) and the
same sequential noise stream as our harness. On resume, earlier evaluations are replayed in
order to bring the noise stream back to where it was, as our harness does.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from aobench.tasks import SPECS, make_task
from bbo.core import (EvaluationResult, FloatParam, ObjectiveDirection, ObjectiveSpec, SearchSpace,
                      TaskDescriptionRef, TaskSpec, TrialObservation, TrialSuggestion)
from bbo.experiments.io import read, save
from bbo.experiments.tasks import PaperTask

PREFIX = "aobench_"
TASKS = tuple(PREFIX + key for key in SPECS)
OBJECTIVE = "value"


def initial_design(dim: int, seed: int) -> list[list[float]]:
    """Their protocol's shared initialization: 2d scrambled-Sobol points on [-5, 5]^d."""
    n = 2 * dim
    unit = qmc.Sobol(d=dim, scramble=True, seed=int(seed)).random_base2(m=math.ceil(math.log2(n)))[:n]
    return qmc.scale(unit, np.full(dim, -5.0), np.full(dim, 5.0)).tolist()


def short_task(dim: int, noisy: bool, initial: int, budget: int) -> str:
    noise = ("Evaluations are noisy: repeated evaluations of the same configuration differ, by an unknown amount."
             if noisy else "Evaluations are deterministic for this fixed task.")
    return f"""# Anonymous scalar optimization

Optimize an unknown scalar objective over {dim} bounded numerical parameters. {noise}

Objective: minimize `{OBJECTIVE}`.

Budget: {initial} shared initial observations and {budget} new evaluations ({initial + budget} total).

## Submission

Provide one complete finite configuration within the declared parameter types and bounds. Only the host returns objective observations.

## Read details as needed

There are {dim} active parameters. get_search_space supports names, query, optional annotated groups and paged index/details views.

get_task_context sections: overview, submission. Read scoring rules and relevant mechanisms before choosing a candidate.

get_trial_history and get_incumbent return scores first; request parameter_names to inspect selected values.

Follow instructions.md: submit_candidate accepts a full config or workspace JSON file directly; write_candidate is optional.
"""


class AobenchTask(PaperTask):
    """One of our tasks, with the attributes AgenticBBO-Bench's runner reads from a PaperTask."""

    def __init__(self, name, *, suite="main", seed=0, journal=None, information="full", **_ignored):
        if not name.startswith(PREFIX) or name[len(PREFIX):] not in SPECS:
            raise ValueError(f"Unknown aobench task {name!r}; available: {', '.join(TASKS)}")
        key = name[len(PREFIX):]
        self.key, self.seed = key, int(seed)
        self.raw = make_task(key, seed=self.seed)  # evaluated in order: the noise stream is sequential
        dim, spec = self.raw.dim, self.raw.spec
        initial = 2 * dim
        # visible_task_id never names the task: the agent sees an opaque id, as on their BBOB tasks
        visible = "task_" + __import__("hashlib").sha256(f"aobench/{key}".encode()).hexdigest()[:12]
        self.row = dict(task=name, family="BBOB", seed=self.seed, initial=initial, budget=spec.budget - initial,
                        total=spec.budget, visible_task_id=visible, case_id=f"{visible}__s{self.seed}")
        self.suite, self.journal = suite, None if journal is None else Path(journal)
        self.codec, self.instructions, self.anonymous = None, None, True
        self.dbtune_url = self.placement_url = None
        if information != "full":
            raise ValueError("Our tasks are anonymous already; --information does not apply")
        text = short_task(dim, spec.beta > 0, initial, self.row["budget"])
        overview = text.split("\n## Submission")[0].strip()
        submission = ("Provide one complete finite configuration within the declared parameter types and bounds. "
                      "Only the host returns objective observations.")
        parameters = [dict(name=f"x{i}", type="float", low=-5.0, high=5.0, log=False, default=0.0) for i in range(dim)]
        self.documents = dict(protocol_version=2, short_task=text,
                              sections=dict(overview=overview, submission=submission), parameters=parameters)
        # The runner wants the description as a file; its path names only the opaque id.
        description = Path(tempfile.gettempdir()) / "agentic_bbo_tasks" / f"{visible}__s{self.seed}.md"
        description.parent.mkdir(parents=True, exist_ok=True)
        description.write_text(text)
        self._spec = TaskSpec(name=visible, search_space=SearchSpace(
                FloatParam(name=p["name"], low=-5.0, high=5.0, default=0.0) for p in parameters),
            objectives=(ObjectiveSpec(OBJECTIVE, ObjectiveDirection.MINIMIZE),), max_evaluations=spec.budget,
            metadata={}, description_ref=TaskDescriptionRef(task_id=visible, primary_path=description))
        self._raw_objective = self._spec.primary_objective
        self.prefix = []
        for i, x in enumerate(initial_design(dim, self.seed)):
            config = {f"x{j}": float(v) for j, v in enumerate(x)}
            y = self.raw.evaluate(np.array(x)).y
            self.prefix.append(TrialObservation.from_evaluation(TrialSuggestion(config=config, trial_id=i),
                                                                EvaluationResult(objectives={OBJECTIVE: y})))
        self._done = initial

    def _x(self, config) -> np.ndarray:
        return np.array([float(config[f"x{i}"]) for i in range(self.raw.dim)])

    def _catch_up(self, k: int) -> None:
        """Replay journaled evaluations before trial k, so the noise stream is where it was."""
        while self._done < k:
            req = self.journal / "evaluations" / f"request_{self._done}.json"
            if not req.exists():
                raise RuntimeError(f"Trial {k} requested before trial {self._done} was evaluated")
            self.raw.evaluate(self._x(read(req)["config"]))
            self._done += 1

    def evaluate(self, suggestion):
        k = suggestion.trial_id
        if k is None or not self.row["initial"] <= k < self.row["total"]:
            raise ValueError("Objective call outside the new-evaluation budget")
        if self.journal is None:
            raise RuntimeError("Dry-run task must not evaluate an objective")
        if k < self._done:
            raise RuntimeError(f"Trial {k} evaluated twice")
        self._catch_up(k)
        request = dict(trial_id=k, config=suggestion.config)
        req, resp = (self.journal / "evaluations" / f"{kind}_{k}.json" for kind in ("request", "response"))
        if req.exists() and read(req) != request:
            raise RuntimeError("Changed evaluator request; refusing a different evaluation")
        ev = self.raw.evaluate(self._x(suggestion.config))
        self._done = k + 1
        result = dict(status="success", objectives={OBJECTIVE: ev.y}, elapsed_seconds=ev.elapsed)
        if resp.exists() and read(resp)["objectives"][OBJECTIVE] != ev.y:
            raise RuntimeError("Replayed evaluation differs from the journal; the noise stream is out of step")
        save(req, request)
        save(resp, result)
        return EvaluationResult(objectives={OBJECTIVE: ev.y}, elapsed_seconds=ev.elapsed)

    def evaluate_final(self, suggestion):
        return None

    def cleanup(self):
        pass


def export(run_dir: Path, out: Path, method: str = "agentic_bbo", pad: bool = False) -> Path:
    """Write a finished run as `<out>/<task>/<method>/seed_<s>.csv` (eval, y, regret), our results format.

    regret is the noise-free regret of the best point observed so far, recomputed from the configurations,
    so nothing beyond the observed value ever went through their runner.

    pad: for a run that crashed before its budget, carry its incumbent to the end of the budget (y is
    left empty on those rows): the method keeps what it had found. Without pad such a run is refused.
    """
    settings = read(run_dir / "settings.json")
    name, seed = settings["row"]["task"], settings["row"]["seed"]
    key = name[len(PREFIX):]
    task = make_task(key, seed=seed)
    rows = [json.loads(line) for line in (run_dir / "trials.jsonl").read_text().splitlines() if line.strip()]
    trials = sorted((r for r in rows if "trial_id" in r and r.get("status") == "success"), key=lambda r: r["trial_id"])
    best_y, regret, lines = math.inf, math.inf, ["eval,y,regret"]
    for i, r in enumerate(trials, 1):
        y = float(r["objectives"][OBJECTIVE])
        if y < best_y:
            x = np.array([float(r["config"][f"x{j}"]) for j in range(task.dim)])
            best_y, regret = y, float(task._problem(x)) - task.f_opt
        lines.append(f"{i},{y!r},{regret!r}")
    total = settings["row"]["total"]
    if len(trials) < total:
        if not pad:
            raise ValueError(f"{run_dir}: {len(trials)} of {total} evaluations; pass pad to carry a crashed run on")
        lines += [f"{i},,{regret!r}" for i in range(len(trials) + 1, total + 1)]
    path = out / key / method / f"seed_{seed}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path
