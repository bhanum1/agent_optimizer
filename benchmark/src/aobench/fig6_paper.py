"""Figure 6 of the paper: Cheapest Lunch on four open records, against the literature's milestones.

  python -m aobench.fig6_paper --out benchmark/figures/fig6/fig6_paper

Data in benchmark/records/: literature_results.csv (published results; rows with plotted=yes) and
campaign_trajectories.csv (each campaign's incumbent improvements, elapsed seconds, and its reference,
the previous best record), both from the authors' Figure 6 reproduction package.

House style (phdstyle). Each part of the prompt keeps one colour wherever it appears: the task in sage,
the campaign resources in teal, the objective in raspberry, the previous best in blue (the dashed line
at zero gap and the band below it), Cheapest Lunch in violet and the literature in amber.

(a) The prompt a user gives Cheapest Lunch, and the fixed resources of every campaign.
(b) Gap to the previous best (objective minus record; lower is better) per task: the literature's
    milestones by publication year, equally spaced, then the campaign's best so far against
    log10(1 + elapsed minutes), ticks in minutes.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from math import log10
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import phdstyle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

DATA = Path("benchmark/records")
C = phdstyle.colors
OURS, LIT, TASK, RES, GOAL, BEST = (phdstyle.primary, C["amber"], C["sage"], phdstyle.secondary,
                                    C["raspberry"], C["blue"])
INK, REF, GRID = phdstyle.neutral["text"], phdstyle.neutral["reference"], phdstyle.neutral["grid"]
SIZE = phdstyle.palette["fonts"]["size"]
W, H = phdstyle.figsize("double", 1)[0], 6.2
# key, name, objective, gap axis label, gap scale, how the record is written
TASKS = [("STAR2D100", "Star discrepancy", "Minimize the star discrepancy of 100 points in the unit square.",
          "Discrepancy gap ($\\times10^{-4}$)", 1e4, "{:.8f}"),
         ("2EWH", "Off-lattice protein folding", "Minimize the folding energy of 2EWH in the 3D AB model.",
          "Energy gap", 1, "{:.4f}"),
         ("TET14", "Tetrahedral cubature", "Minimize the number of nodes in a fully symmetric degree-14 rule.",
          "Node-count gap", 1, "{:.0f} nodes"),
         ("NR60-1", "Unequal-circle packing",
          "Minimize the radius of a circular container that fits 60 fixed-size circles without overlap.",
          "Container radius gap", 1, "{:.3f}")]
SPLIT = 0.41  # share of the x axis the publication years take
MINUTES = 1500  # the 25 h that cover the longest campaign (23 h)


def load(data):
    lit, run, ref = defaultdict(list), defaultdict(list), {}
    with open(data / "literature_results.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["plotted"] == "yes":
                lit[r["benchmark"]].append((int(r["year"]), float(r["objective"])))
    with open(data / "campaign_trajectories.csv", newline="") as f:
        for r in csv.DictReader(f):
            run[r["benchmark"]].append((float(r["elapsed_seconds"]) / 60, float(r["objective_gap"])))
            ref[r["benchmark"]] = float(r["campaign_reference"])
    return lit, run, ref


def x_time(m):
    return SPLIT + (1 - SPLIT) * log10(1 + m) / log10(1 + MINUTES)


def trajectory(ax, lit, run, ref, label, scale, integer):
    years = [y for y, _ in lit]
    xs = [SPLIT * i / len(years) for i in range(len(years))]
    hist = [(v - ref) * scale for _, v in lit]
    t = [x_time(m) for m, _ in run]
    g = [v * scale for _, v in run]
    lo, hi = min(g) - 0.07 * max(hist), 1.13 * max(hist)
    ax.set(xlim=(-0.045, 1.045), ylim=(lo, hi), ylabel=label)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=integer))
    ax.axhspan(lo, 0, color=BEST, alpha=0.08, lw=0, zorder=0)
    ax.axhline(0, color=BEST, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.axvline(SPLIT, color=GRID, lw=0.6, zorder=1)
    ax.step(xs + [SPLIT], hist + [g[0]], where="post", color=LIT, lw=1.2, zorder=3)
    ax.plot(xs, hist, "o", color=LIT, ms=3, mec="white", mew=0.4, zorder=4)
    ax.step(t, g, where="post", color=OURS, lw=1.2, zorder=3)
    ax.plot(t[-1], g[-1], "o", color=OURS, ms=3, mec="white", mew=0.4, zorder=4)
    ticks = [0, 1, 10, 100, 1000]
    ax.set_xticks(xs + [x_time(m) for m in ticks], [*map(str, years), *map(str, ticks)])
    for tick, col in zip(ax.xaxis.get_major_ticks(), [LIT] * len(years) + [OURS] * len(ticks), strict=True):
        tick.tick1line.set_color(col)
    tr = ax.get_xaxis_transform()
    ax.text(SPLIT / 2, -0.15, "Publication year", ha="center", va="top", transform=tr)
    ax.text((SPLIT + 1) / 2, -0.15, "Campaign time (min, log scale)", ha="center", va="top", transform=tr)


def card(ax, name, goal, record):
    """The task as the prompt fills it in, in the empty top right of its panel."""
    lines = [(name, TASK), *[(s, GOAL) for s in _wrap(goal, 26)], (record, BEST)]
    x0, y1, dy = 0.44, 0.97, 0.085
    y0 = y1 - dy * len(lines) - 0.05
    ax.add_patch(FancyBboxPatch((x0, y0), 1.0 - x0, y1 - y0, transform=ax.transAxes,
                                boxstyle="round,pad=0,rounding_size=0.03", fc="white", ec=INK, lw=0.6,
                                zorder=5, mutation_aspect=1.6))
    for i, (s, col) in enumerate(lines):
        ax.text(x0 + 0.03, y1 - 0.035 - dy * i, s, color=col, va="top", transform=ax.transAxes, zorder=6,
                fontweight="bold" if i == 0 else "normal")


def _wrap(s, n):
    out, line = [], ""
    for w in s.split():
        if line and len(line) + 1 + len(w) > n:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    return [*out, line]


def person(ax):
    """A user at a laptop, seen from the side: context, so the reference grey."""
    kw = dict(color=REF, lw=0)
    ax.add_patch(Circle((0.66, 0.86), 0.1, **kw))  # head
    ax.add_patch(FancyBboxPatch((0.56, 0.3), 0.2, 0.42, boxstyle="round,pad=0,rounding_size=0.08", **kw))
    ax.add_patch(FancyBboxPatch((0.56, 0.3), 0.36, 0.1, boxstyle="round,pad=0,rounding_size=0.04", **kw))  # thigh
    ax.add_patch(FancyBboxPatch((0.84, 0.0), 0.08, 0.36, boxstyle="round,pad=0,rounding_size=0.04", **kw))  # shin
    ax.plot([0.62, 0.42], [0.62, 0.5], color=REF, lw=4, solid_capstyle="round")  # arm to the keys
    ax.plot([0.0, 0.48], [0.46, 0.46], color=INK, lw=1.2, solid_capstyle="round")  # desk
    ax.plot([0.08, 0.08], [0.0, 0.46], color=INK, lw=1.2)
    ax.plot([0.1, 0.4], [0.49, 0.49], color=INK, lw=1.6, solid_capstyle="round")  # laptop base
    ax.plot([0.1, 0.02], [0.49, 0.86], color=INK, lw=1.6, solid_capstyle="round")  # laptop screen
    for x, y, r in ((0.8, 1.05, 0.03), (0.88, 1.13, 0.045)):
        ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=0.6))
    ax.set(xlim=(-0.05, 1.0), ylim=(-0.02, 1.2), aspect="equal")
    ax.set_axis_off()


def _run(ax, x, y, parts):
    """Coloured pieces of one line, each placed after the last at draw time, so spacing holds in every backend."""
    t = None
    for s, col, wt in parts:
        kw = dict(color=col, fontweight=wt, va="baseline")
        t = (ax.text(x, y, s, **kw) if t is None
             else ax.annotate(s, xy=(1, y), xycoords=(t, "data"), **kw))


def prompt(ax):
    """The prompt, each placeholder in its colour, and the resources it points to."""
    ax.set(xlim=(0, W), ylim=(0, 1.0))
    ax.set_axis_off()
    for x0, x1, ec in ((1.05, 4.55, INK), (4.85, W - 0.05, RES)):
        ax.add_patch(FancyBboxPatch((x0, 0.05), x1 - x0, 0.9, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc="white", ec=ec, lw=0.8))
    rows = [[("Use ", INK, "normal"), ("/CheapestLunch", OURS, "bold"), (" to optimize ", INK, "normal"),
             ("<task_name>", TASK, "bold")],
            [("using fixed ", INK, "normal"), ("<Campaign resources>", RES, "bold"), (".", INK, "normal")],
            [("Objective is to ", INK, "normal"), ("<optimization_target>", GOAL, "bold"), (",", INK, "normal")],
            [("where the previous best record is ", INK, "normal"), ("<previous_best>", BEST, "bold"),
             (".", INK, "normal")]]
    for i, row in enumerate(rows):
        _run(ax, 1.2, 0.75 - 0.2 * i, row)
    res = [[("<Campaign resources>", RES, "bold")], [("Time: ", INK, "bold"), ("24 hours", INK, "normal")],
           [("Compute: ", INK, "bold"), ("32 CPUs, 32 GB RAM", INK, "normal")],
           [("API budget: ", INK, "bold"), ("US$100 maximum", INK, "normal")]]
    for i, row in enumerate(res):
        _run(ax, 5.0, 0.75 - 0.2 * i, row)


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=Path("benchmark/figures/fig6/fig6_paper"))
    a = p.parse_args(argv)
    phdstyle.use()
    fig = plt.figure(figsize=(W, H))

    def inches(x, y, w, h):
        return fig.add_axes((x / W, y / H, w / W, h / H))

    top = H - 0.2
    axp = inches(0.05, top - 0.95, 0.85, 0.95)
    axa = inches(0, top - 1.0, W, 1.0)
    person(axp)
    prompt(axa)
    lit, run, ref = load(a.data)
    w, h = 2.75, 1.6
    pos = [(0.6, 2.85), (4.35, 2.85), (0.6, 0.75), (4.35, 0.75)]
    axes = []
    for (key, name, goal, label, scale, fmt), (x, y) in zip(TASKS, pos, strict=True):
        ax = inches(x, y, w, h)
        trajectory(ax, lit[key], run[key], ref[key], label, scale, key == "TET14")
        card(ax, name, goal, fmt.format(ref[key]).replace("-", "−"))
        axes.append(ax)
    fig.legend(handles=[Line2D([], [], color=LIT, lw=1.2, marker="o", ms=3, label="Literature milestones"),
                        Line2D([], [], color=OURS, lw=1.2, label="Cheapest Lunch"),
                        Line2D([], [], color=BEST, lw=0.8, ls=(0, (3, 2)), label="Previous best")],
               loc="lower center", bbox_to_anchor=(0.5, 0), ncols=3, frameon=False)
    fig._phd_letters = [(axa, axa.set_title("a", loc="left", fontsize=SIZE, fontweight="bold")),  # type: ignore[attr-defined]
                        (axes[0], axes[0].set_title("b", loc="left", fontsize=SIZE, fontweight="bold", pad=10))]
    # Helvetica's subset has no fi ligature glyph, so the PDF would drop it.
    for t in fig.findobj(plt.Text):
        t.set_fontfeatures(["-liga"])
    phdstyle.save(fig, a.out)
    print(f"wrote {a.out} (.svg, .pdf and .png)")


if __name__ == "__main__":
    main()
