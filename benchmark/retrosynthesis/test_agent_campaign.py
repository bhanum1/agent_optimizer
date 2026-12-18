"""Offline tests of the program search harness: the fake agent, a stub evaluator, no model calls.

    cd benchmark/retrosynthesis && uv run --project ../.. python -m unittest -q test_agent_campaign
"""

import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import agent_campaign as a
import validate


class FakeCampaign(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.targets = self.root / "targets.csv"
        with self.targets.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "tier", "heavy_atoms", "smiles"])
            w.writerows([["t1", "Easy", 20, "CCO"], ["t2", "Hard", 30, "CCN"]])
        self.invalid = set()

    def args(self, budget=5, fresh=False):
        return argparse.Namespace(
            out=self.root / "run", assets=self.root, targets=self.targets, trial=a.HERE / "trial.json",
            agent="fake", model="claude-opus-5-5", effort="xhigh", budget=budget, call_timeout=60, max_calls=20,
            retro_python=Path("/nonexistent"), memory_per_worker_gb=6.0, image=None, fresh=fresh,
            remote_host=None, remote_root=None, remote_assets=None, account=None, walltime="00:30:00",
            poll_seconds=1, partition=None)

    def stub(self, campaign, case):
        settings = json.loads((case / "settings.json").read_text())
        if settings.get("w") in self.invalid:
            return a.INVALID
        (case / "evaluation").mkdir(exist_ok=True)
        for i, target in enumerate(campaign.panel):
            (case / "evaluation" / f"target-{i:03d}.json").write_text(json.dumps(
                {"id": target, "solved": i == 0, "nodes": 10, "fitness": 0.5 + settings.get("w", 0) / 1000,
                 "search_seconds": 1.0, "iterations": 100, "first_solution_seconds": None}))
        return 0

    def run_campaign(self, **kw):
        campaign = a.ProgramCampaign(self.args(**kw))
        with patch.object(a.ProgramCampaign, "evaluate", lambda s, case: self.stub(s, case)):
            return campaign, campaign.run()

    def test_spends_exact_budget_with_mirrored_record(self):
        campaign, reason = self.run_campaign()
        self.assertEqual(reason, "budget")
        ws = campaign.workspace
        rows = campaign.rows()
        self.assertEqual(sum(r["status"] == "measured" for r in rows), 5)
        self.assertEqual([r["block"] for r in rows], ["1", "1", "2", "2", "3"])
        decisions = (ws / "decisions.md").read_text()
        self.assertIn("## Block 1 (after 0 of 5 measurements)", decisions)
        self.assertIn("## Block 3 (after 4 of 5 measurements)", decisions)
        self.assertIn("**Rationale:** fake agent.", decisions)
        self.assertTrue((ws / "blocks" / "002_fake2_optimizer.py").is_file())
        self.assertEqual(len(list((ws / "results").glob("*.csv"))), 5)
        self.assertEqual(json.loads((ws / "status.json").read_text())["remaining"], 0)
        self.assertNotIn("Easy", (ws / "targets.csv").read_text())  # tiers come from default runs: withheld
        calls = [json.loads(line) for line in (campaign.out / "calls.jsonl").read_text().splitlines()]
        self.assertEqual([c["measurements"] for c in calls], [2, 2, 1])
        self.assertTrue((campaign.out / "calls" / "001" / "context.md").is_file())

    def test_invalid_measurements_do_not_use_budget(self):
        self.invalid = {10.0}
        campaign, reason = self.run_campaign(budget=3)
        self.assertEqual(reason, "budget")
        statuses = [r["status"] for r in campaign.rows()]
        self.assertEqual(statuses.count("invalid"), 1)
        self.assertEqual(statuses.count("measured"), 3)

    def test_resume_finishes_an_interrupted_block(self):
        calls = []

        def crash(s, case):
            calls.append(case)
            if len(calls) == 2:
                raise RuntimeError("node lost")
            return self.stub(s, case)

        campaign = a.ProgramCampaign(self.args())
        with patch.object(a.ProgramCampaign, "evaluate", crash), self.assertRaises(RuntimeError):
            campaign.run()
        self.assertEqual([r["status"] for r in campaign.rows()], ["measured", "pending"])
        campaign, reason = self.run_campaign()
        self.assertEqual(reason, "budget")
        self.assertEqual(len(campaign.rows()), 5)
        self.assertEqual((campaign.workspace / "decisions.md").read_text().count("## Block 1 "), 1)

    def test_cluster_sends_a_listed_block_as_one_batch(self):
        batches = []

        def cluster(s, record, cases):
            batches.append(len(cases))
            return [self.stub(s, case) for case in cases]

        args = self.args()
        args.remote_host, args.remote_root, args.account = "cluster", "/scratch/x", "ctb-moosavi5"
        args.remote_assets = "/scratch/x/assets"
        campaign = a.ProgramCampaign(args)
        with patch.object(a.ProgramCampaign, "cluster_evaluate", cluster):
            self.assertEqual(campaign.run(), "budget")
        # Block 1 lists two points, so they go together; block 2's optimizer stays one at a time.
        self.assertEqual(batches, [2, 1, 1, 1])
        self.assertEqual(sum(r["status"] == "measured" for r in campaign.rows()), 5)

    def test_array_spec_folds_indices_into_ranges(self):
        # A spelled-out list of a few hundred indices is what sbatch rejected mid-campaign.
        self.assertEqual(a.array_spec(range(230)), "0-229")
        self.assertEqual(a.array_spec([0, 1, 2, 5, 6, 9]), "0-2,5-6,9")
        self.assertEqual(a.array_spec([7]), "7")
        self.assertEqual(a.array_spec([]), "")
        with self.assertRaisesRegex(RuntimeError, "MaxArraySize"):
            a.array_spec([0, a.MAX_ARRAY_INDEX + 1])

    def test_validate_refuses_repeats_and_bad_proposals(self):
        campaign, _ = self.run_campaign(budget=2)
        ws = campaign.workspace
        (ws / "agent" / "proposal.json").write_text(json.dumps(
            {"label": "again", "program": "work/fake.py", "points": [{"w": 10.0}]}))
        (ws / "agent" / "decision.md").write_text("x")
        with self.assertRaisesRegex(validate.Invalid, "already measured"):
            validate.check(ws, 5)
        (ws / "work" / "bad.py").write_text("def other():\n    pass\n")
        (ws / "agent" / "proposal.json").write_text(json.dumps(
            {"label": "bad", "program": "work/bad.py", "points": [{}]}))
        with self.assertRaisesRegex(validate.Invalid, "no top-level rescore"):
            validate.check(ws, 5)
        (ws / "agent" / "proposal.json").write_text(json.dumps(
            {"label": "big", "program": "work/fake.py", "points": [{"w": 1.0}, {"w": 2.0}]}))
        with self.assertRaisesRegex(validate.Invalid, "1 to 1"):
            validate.check(ws, 1)


if __name__ == "__main__":
    unittest.main()
