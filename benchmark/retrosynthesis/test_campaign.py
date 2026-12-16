"""Offline tests of budget accounting, resume, and provider stops."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import campaign as c


class CoverageTrial(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.targets = c.HERE / "training_targets.csv"
        self.panel = ["a", "b"]
        self.trial = {**c.load(c.HERE / "trial.json"), "successful_candidate_budget": 3}
        self.args = argparse.Namespace(out=self.out, trial=c.HERE / "trial.json", targets=self.targets,
                                      assets=self.out, workers=2, image=None, executor="local")

    def measurement(self, assets, program, settings, output, targets, trial, workers, image):
        output.mkdir(parents=True, exist_ok=True)
        for i, target in enumerate(self.panel):
            c.save(output / f"target-{i:03d}.json", {"id": target, "solved": i == 0,
                   "fitness": 0.75 + i/10, "search_seconds": 1})
        return 0

    def test_adaptive_blocks_resume_and_exact_budget(self):
        blocks = [{"decision": "first", "source": c.IDENTITY, "settings": [{"weight": 1}]},
                  {"decision": "refine", "source": c.IDENTITY, "count": 2,
                   "optimizer_source": "def suggest(history, step):\n    return {'weight': len(history)}"}]
        lengths = []
        def sandbox(mounts, out, command, image):
            data = c.load(mounts[2][0])
            lengths.append(len(data["history"]))
            out.mkdir(parents=True)
            c.save(out / "point.json", {"weight": len(data["history"])})
            return 0
        interrupted = True
        def evaluate(*args):
            nonlocal interrupted
            if args[3].parent.name == "case-001" and interrupted:
                interrupted = False
                return 1
            return self.measurement(*args)
        with patch.object(c, "credentials", return_value="test"), patch.object(c, "propose", side_effect=blocks) as api, \
                patch.object(c, "evaluate", side_effect=evaluate), patch.object(c, "isolated", side_effect=sandbox):
            with self.assertRaisesRegex(RuntimeError, "resume"):
                c.run(self.args, self.trial, self.panel)
            c.run(self.args, self.trial, self.panel)
            c.run(self.args, self.trial, self.panel)
        self.assertEqual(api.call_count, 2)
        self.assertEqual(lengths, [1, 2])
        self.assertEqual(c.load(self.out / "status.json")["completed"], 3)

    def test_invalid_candidate_and_incomplete_panel(self):
        block = {"decision": "test", "source": c.IDENTITY, "settings": [{}]}
        with patch.object(c, "credentials", return_value="test"), patch.object(c, "propose", return_value=block), \
                patch.object(c, "evaluate", side_effect=[42, 0]):
            with self.assertRaisesRegex(ValueError, "Incomplete target"):
                c.run(self.args, self.trial, self.panel)
        self.assertEqual(c.load(self.out / "status.json")["rejected_candidates"], 1)
        self.assertEqual(c.load(self.out / "status.json")["completed"], 0)

    def test_refusal_never_counts_or_retries(self):
        response = Mock(status_code=200, headers={})
        response.json.return_value = {"model": self.trial["model"], "stop_reason": "refusal", "usage": {}, "content": []}
        with patch.object(c, "credentials", return_value="test"), patch.object(c.requests, "post", return_value=response) as api:
            with self.assertRaisesRegex(RuntimeError, "refusal"):
                c.run(self.args, self.trial, self.panel)
            with self.assertRaisesRegex(RuntimeError, "Incomplete model call"):
                c.run(self.args, self.trial, self.panel)
        self.assertEqual(api.call_count, 1)
        self.assertEqual(api.call_args.kwargs["json"]["output_config"]["effort"], "xhigh")
        self.assertEqual(c.load(self.out / "status.json")["completed"], 0)


if __name__ == "__main__":
    unittest.main()
