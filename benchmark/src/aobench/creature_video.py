"""Watch the creatures run: render the best brain found by each campaign, side by side, as a GIF.

A source is a campaign folder: an agent campaign (`<out>/<task>/agent/seed_<s>`, whose workspace
holds data.csv) or a baseline's result (`<out>/<task>/<solver>/seed_<s>.csv`, next to its
`seed_<s>.best.json`). `--at` renders the best brain each source had found after that many
episodes, instead of its final one; give one source and several `--at` to watch a campaign learn.

    python -m aobench.creature_video --task cheetah --out runs/creatures/cheetah.gif \\
        runs/creatures/cheetah_blind/agent/seed_0 runs/creatures/cheetah/agent/seed_0 \\
        runs/creatures/cheetah_blind/cma_es/seed_0.csv
    python -m aobench.creature_video --task cheetah --out runs/creatures/learning.gif \\
        runs/creatures/cheetah/agent/seed_0 --at 1 50 200 2000
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .creatures import HIGH, LOW, CreatureTask, rollout


def brain(source: Path, upto: int | None = None) -> tuple[np.ndarray, float, int]:
    """(parameters in physical units, reward, episodes used) of the best brain a campaign found."""
    if source.suffix == ".csv":  # a baseline: its best point is saved; a prefix needs the y column
        best = json.loads(source.with_name(source.stem + ".best.json").read_text())
        if upto is not None:
            raise SystemExit(f"{source}: baselines keep only their final best brain; drop --at")
        n = len(source.read_text().splitlines()) - 1
        return np.array(best["params"]), -best["y"], n
    workspace = Path((source / "workspace.txt").read_text().strip())
    data = workspace / ".agentoptimizer" / "data.csv"
    task_key = source.parent.parent.name
    task = CreatureTask(task_key)
    with open(data, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "measured" and r[task.objective] != ""]
    rows = rows[:upto] if upto else rows
    r = max(rows, key=lambda r: float(r[task.objective]))
    v = np.array([float(r[c]) for c in task.columns])
    params = task.physical(v) if task.blind else np.clip(v, LOW, HIGH)
    return params, float(r[task.objective]), len(rows)


def draw(pose: np.ndarray, text: str, w: int, h: int, scale: float = 90.0):
    """One panel: the body side-on, followed by the view, over a ground line marked every metre."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    cx = (pose[0, 0] + pose[0, 2]) / 2  # the torso is the first capsule
    ground = h - 40

    def px(x, z):
        return (w / 2 + (x - cx) * scale, ground - z * scale)

    d.line([(0, ground), (w, ground)], fill=(120, 120, 120), width=2)
    for m in range(int(np.floor(cx - w / 2 / scale)), int(np.ceil(cx + w / 2 / scale)) + 1):
        x, _ = px(m, 0)
        d.line([(x, ground), (x, ground + (10 if m % 5 == 0 else 5))], fill=(120, 120, 120), width=1)
        if m % 5 == 0:
            d.text((x + 3, ground + 12), f"{m} m", fill=(120, 120, 120))
    for k, (x0, z0, x1, z1, r) in enumerate(pose):
        colour = (214, 140, 60) if k < 2 else (150, 80, 90)  # torso and head, then the legs
        a, b, rad = px(x0, z0), px(x1, z1), max(2, r * scale)
        d.line([a, b], fill=colour, width=int(2 * rad))
        for c in (a, b):
            d.ellipse([c[0] - rad, c[1] - rad, c[0] + rad, c[1] + rad], fill=colour)
    d.line([(w - 1, 0), (w - 1, h)], fill=(200, 200, 200), width=1)
    d.multiline_text((8, 6), text, fill=(0, 0, 0))
    return np.asarray(im)


def label_of(source: Path) -> str:
    if source.suffix == ".csv":
        return source.parent.name.replace("_", "-").upper()
    task = source.parent.parent.name
    return "agent, blind" if task.endswith("_blind") else "agent, named"


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m aobench.creature_video", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--task", default="cheetah", help="the creature (sets the environment)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--at", nargs="*", type=int, help="episodes after which to take each best brain")
    p.add_argument("--seconds", type=float, default=12.0, help="simulated seconds to show")
    p.add_argument("--size", type=int, default=420, help="panel width in pixels")
    a = p.parse_args(argv)

    import imageio.v2 as imageio

    env_id = CreatureTask(a.task).spec.env
    panels = []
    for src in a.sources:
        for upto in (a.at or [None]):
            params, reward, used = brain(src, upto)
            title = label_of(src) if not a.at else f"after {used} episodes"
            seed = int(src.stem.split("_")[1])  # seed_<s> or seed_<s>.csv: the start state it was scored from
            panels.append((title, reward, params, seed))
    videos = []
    for title, reward, params, seed in panels:
        total, poses, x = rollout(env_id, params, seed=seed, trace=True)
        print(f"{title}: reward {total:.0f} (recorded {reward:.0f}), ran {x:.1f} m in 50 s", flush=True)
        videos.append((title, poses))
    steps = int(a.seconds / 0.05)
    images = []
    for t in range(0, steps, 2):  # every other control step: 10 frames per simulated second
        row = []
        for title, poses in videos:
            pose = poses[min(t, len(poses) - 1)]
            x = (pose[0, 0] + pose[0, 2]) / 2
            row.append(draw(pose, f"{title}\nt = {t * 0.05:4.1f} s   x = {x:5.1f} m", a.size, a.size // 2 + 40))
        images.append(np.concatenate(row, axis=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(a.out, images, duration=0.1, loop=0)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
