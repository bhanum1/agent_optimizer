"""Verify sandbox isolation and optionally run one real target without an API call."""

import argparse
import csv
import json
import tempfile
from pathlib import Path

from isolate import evaluate, isolated

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--assets", type=Path, help="Also run one published training target through the evaluator")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="retro-preflight-") as temp:
        folder = Path(temp)
        script = folder / "check.py"
        script.write_text(
            'import os\nfrom pathlib import Path\nimport onnxruntime\n'
            'from aizynthfinder.aizynthfinder import AiZynthFinder\n'
            'assert not any("API_KEY" in k or "AUTH_TOKEN" in k for k in os.environ)\n'
            'Path("/out/ok").write_text(str(onnxruntime.get_available_providers()))\n'
        )
        rc = isolated([(script, "/app/evaluate.py")], folder / "out", ["/app/evaluate.py"], args.image)
        if rc or not (folder / "out/ok").is_file():
            raise SystemExit("Sandbox preflight failed:\n" + (folder / "evaluator.log").read_text()[-3000:])
        print("Sandbox ready. ONNX providers:", (folder / "out/ok").read_text(), flush=True)
        if args.assets:
            source = folder / "identity.py"
            source.write_text("def rescore(actions, priors, molecules):\n    return list(priors)\n")
            settings = folder / "settings.json"
            settings.write_text("{}")
            with (HERE / "training_targets.csv").open() as f:
                row = next(t for t in csv.DictReader(f) if t["tier"] == "Easy")
            panel = folder / "panel.csv"
            with panel.open("w") as f:
                writer = csv.DictWriter(f, row.keys())
                writer.writeheader()
                writer.writerow(row)
            rc = evaluate(args.assets, source, settings, folder / "real", panel, HERE / "trial.json", 1, args.image)
            if rc:
                raise SystemExit("Real-target check failed:\n" + (folder / "evaluator.log").read_text()[-3000:])
            summary = json.loads((folder / "real" / "summary.json").read_text())
            if summary["completed"] != 1:
                raise SystemExit("Real-target check returned an incomplete panel")
            print("Real-target check:", summary)


if __name__ == "__main__":
    main()
