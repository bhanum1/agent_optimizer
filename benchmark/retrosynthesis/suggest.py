"""Entry point inside the offline worker sandbox for an adaptive block."""

import json
import runpy
import traceback
from pathlib import Path


def main():
    args = json.loads(Path("/app/settings.json").read_text())
    suggest = runpy.run_path("/app/rescorer.py")["suggest"]
    point = suggest(args["history"], args["step"])
    if not isinstance(point, dict):
        raise ValueError("Expected a settings dictionary")
    Path("/out/point.json").write_text(json.dumps(point, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(42)
