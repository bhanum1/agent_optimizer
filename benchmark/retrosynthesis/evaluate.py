"""Evaluate one policy. A completed target is an atomic checkpoint."""

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import random
import runpy
import statistics
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from aizynthfinder.aizynthfinder import AiZynthFinder
from aizynthfinder.context.policy.expansion_strategies import ExpansionStrategy
from rdkit import Chem, RDLogger


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


class CandidateError(Exception):
    """The proposed program could not run or returned invalid priors."""


class RescoringStrategy(ExpansionStrategy):
    def __init__(self, finder, program, settings):
        super().__init__("rescorer", finder.config)
        self.base = finder.expansion_policy["uspto"]
        self.program = program
        self.settings = settings
        self.stock = finder.stock

    def reset_cache(self):
        try:
            self.rescore = runpy.run_path(str(self.program), init_globals={
                "PARAMS": dict(self.settings), "in_stock": self.stock.__contains__,
                "_HARNESS_STOCK_CONTAINS": self.stock.__contains__,
            })["rescore"]
        except Exception as exc:
            raise CandidateError("Loading rescore failed") from exc

    def get_actions(self, molecules, cache_molecules=None):
        actions, priors = self.base.get_actions(molecules, cache_molecules)
        try:
            scores = list(self.rescore(actions, priors, molecules))
            if len(scores) != len(actions) or any(not math.isfinite(s) or s < 0 for s in scores):
                raise ValueError("Rescorer returned an invalid prior vector")
            if scores and max(scores) == 0:
                raise ValueError("Rescorer returned only zero priors")
        except Exception as exc:
            raise CandidateError("Scoring failed") from exc
        return actions, scores


def initialize(assets, trial, program, settings):
    global finder
    RDLogger.DisableLog("rdApp.*")
    opts = {"search": {"max_transforms": trial["maximum_reaction_steps"],
                       "iteration_limit": trial["iterations_per_target"],
                       "time_limit": trial["seconds_per_target"], "return_first": False},
            "expansion": {"uspto": [str(assets / "uspto_model.onnx"), str(assets / "uspto_templates.csv.gz")]},
            "filter": {"uspto": str(assets / "uspto_filter_model.onnx")},
            "stock": {"zinc": str(assets / "zinc_stock.hdf5")}}
    # The pinned version otherwise sizes ONNX pools from the host CPU topology.
    with patch("aizynthfinder.utils.models._get_thread_count_per_core", return_value=1):
        finder = AiZynthFinder(configdict=opts)
    finder.stock.select("zinc")
    finder.filter_policy.select("uspto")
    if program:
        finder.expansion_policy.load(RescoringStrategy(finder, program, settings))
    finder.expansion_policy.select("rescorer" if program else "uspto")


def measure(job):
    target, trial_seed, out, index = job
    seed = int.from_bytes(hashlib.sha256(f"{trial_seed}/{target['id']}".encode()).digest()[:4], "big")
    np.random.seed(seed)
    random.seed(seed)
    finder.target_smiles = target["smiles"]
    finder.prepare_tree()
    elapsed = finder.tree_search()
    nodes = list(finder.tree.graph())
    solved = any(node.state.is_solved for node in nodes)
    score = 1 + 1 / (1 + len(nodes)) if solved else max(finder.scorers["state score"](node) for node in nodes)
    result = {"id": target["id"], "solved": solved, "nodes": len(nodes), "fitness": score,
              "search_seconds": elapsed, "iterations": finder.search_stats["iterations"],
              "first_solution_seconds": finder.search_stats.get("first_solution_time")}
    save(out / f"target-{index:03d}.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--targets", type=Path, default=Path(__file__).with_name("training_targets.csv"))
    parser.add_argument("--trial", type=Path, default=Path(__file__).with_name("trial.json"))
    parser.add_argument("--rescorer", type=Path, help="Reviewed Python source; omit for the identity policy")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    trial = json.loads(args.trial.read_text())
    settings = json.loads(args.settings.read_text()) if args.settings else {}
    with args.targets.open() as handle:
        targets = list(csv.DictReader(handle))
    ids = [t["id"] for t in targets]
    if args.workers < 1 or not ids or len(set(ids)) != len(ids) or not all(ids):
        parser.error("Expected positive worker count and unique, nonempty target IDs")
    for target in targets:
        mol = Chem.MolFromSmiles(target["smiles"])
        if mol is None or mol.GetNumHeavyAtoms() != int(target["heavy_atoms"]):
            raise ValueError(f"Invalid target {target['id']}")
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {"trial": trial, "target_sha256": digest(args.targets), "settings": settings,
                "candidate_sha256": digest(args.rescorer) if args.rescorer else "identity",
                "evaluator_sha256": digest(Path(__file__))}
    config = args.out / "config.json"
    if config.exists() and json.loads(config.read_text()) != metadata:
        raise ValueError("This evaluation folder belongs to a different policy, panel, or protocol")
    save(config, metadata)
    paths = [args.out / f"target-{i:03d}.json" for i in range(len(targets))]
    jobs = [(t, trial["seed"], args.out, i) for i, t in enumerate(targets) if not paths[i].exists()]
    initargs = (args.assets, trial, args.rescorer, settings)
    if jobs and args.workers == 1:
        initialize(*initargs)
        for job in jobs:
            measure(job)
    elif jobs:
        with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers),
                                 mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize, initargs=initargs) as pool:
            list(pool.map(measure, jobs))
    rows = [json.loads(p.read_text()) for p in paths]
    if [r["id"] for r in rows] != ids:
        raise ValueError("Checkpoint IDs do not match the panel")
    summary = {"completed": len(rows), "solved": sum(r["solved"] for r in rows),
               "fitness": statistics.mean(r["fitness"] for r in rows),
               "search_seconds": sum(r["search_seconds"] for r in rows)}
    save(args.out / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    try:
        main()
    except CandidateError:
        traceback.print_exc()
        raise SystemExit(42)
