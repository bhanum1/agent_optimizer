"""Figure 6 of the paper: Cheapest Lunch on four open records, against the literature's milestones.

  python -m aobench.fig6_paper --out benchmark/figures/fig6/fig6_paper

Data in benchmark/records/: literature_results.csv (published results; rows with plotted=yes) and
campaign_trajectories.csv (each campaign's incumbent improvements, elapsed seconds, and its reference,
the previous best record), both from the authors' Figure 6 reproduction package.

House style (phdstyle), two colours: Cheapest Lunch violet and the literature amber. The literature's
last milestone is the previous best, so the prompt's <previous_best>, the dashed line at zero gap and
the record's value are amber too.

(a) The prompt a user gives Cheapest Lunch, and the fixed resources of every campaign.
(b) Gap to the previous best (objective minus record; lower is better) per task: the literature's
    milestones by publication year, equally spaced, then, after a break, the campaign's best so far
    against log10(1 + elapsed minutes), ticks in minutes.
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
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

DATA = Path("benchmark/records")
OURS, LIT = phdstyle.primary, phdstyle.colors["amber"]
INK, REF = phdstyle.neutral["text"], phdstyle.neutral["reference"]
SIZE = phdstyle.palette["fonts"]["size"]
W, H = phdstyle.figsize("double", 1)[0], 5.7
# key, name, objective, gap axis label, gap scale, how the record is written
TASKS = [("STAR2D100", "Star discrepancy", "Minimize the star discrepancy of 100 points in 2D",
          "Discrepancy gap ($\\times10^{-4}$)", 1e4, "{:.8f}"),
         ("2EWH", "Off-lattice protein folding", "Minimize the 3D AB-model energy of 2EWH",
          "Energy gap", 1, "{:.4f}"),
         ("TET14", "Tetrahedral cubature", "Minimize the nodes of a fully symmetric degree-14 rule",
          "Node-count gap", 1, "{:.0f} nodes"),
         ("NR60-1", "Unequal-circle packing", "Minimize the container radius for 60 unequal circles",
          "Radius gap", 1, "{:.3f}")]
MINUTES = 1500  # the 25 h that cover the longest campaign (23 h)
TICKS = [0, 1, 10, 100, 1000]
LW, MS = 1.2, 3.5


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
    return log10(1 + m) / log10(1 + MINUTES)


def task(axl, axr, lit, run, ref, label, scale, integer, record):
    """Literature on the left axes, the campaign on the right, one y scale, the record at zero."""
    hist = [(v - ref) * scale for _, v in lit]
    g = [v * scale for _, v in run]
    span = max(hist) - min(g)
    axl.set_ylim(min(g) - 0.08 * span, max(hist) + 0.08 * span)
    axl.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=integer))
    axl.set_ylabel(label)

    n = len(hist)
    axl.set_xlim(-0.5, n - 0.5)
    axl.step([*range(n), n - 0.5], [*hist, hist[-1]], where="post", color=LIT, lw=LW, zorder=3)
    axl.plot(range(n), hist, "o", color=LIT, ms=MS, zorder=4)
    axl.set_xticks(range(n), [y for y, _ in lit])
    axl.set_xlabel("Publication year")

    axr.set_xlim(-0.02, 1.0)
    axr.step([x_time(m) for m, _ in run], g, where="post", color=OURS, lw=LW, zorder=3)
    axr.plot(x_time(run[-1][0]), g[-1], "o", color=OURS, ms=MS, zorder=4)
    axr.set_xticks([x_time(m) for m in TICKS], [str(m) for m in TICKS])
    axr.set_xlabel("Campaign time (min)")
    axr.spines["left"].set_visible(False)
    axr.tick_params(axis="y", left=False, labelleft=False)
    axr.annotate(f"Previous best {record}", (1, 0), xycoords=axr.get_yaxis_transform(), xytext=(0, 3),
                 textcoords="offset points", color=LIT, ha="right", va="bottom", zorder=5)
    for ax in (axl, axr):
        ax.axhline(0, color=LIT, lw=0.7, ls=(0, (3, 2)), zorder=2)


def _run(ax, x, y, parts):
    """Pieces of one line in their own weight and colour, each placed after the last at draw time."""
    t = None
    for s, col, wt in parts:
        kw = dict(color=col, fontweight=wt, va="baseline")
        t = (ax.text(x, y, s, **kw) if t is None
             else ax.annotate(s, xy=(1, y), xycoords=(t, "data"), **kw))


def prompt(ax):
    """The prompt as the user types it, and the resources every campaign gets."""
    ax.set(xlim=(0, W), ylim=(0, 1))
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0.05, 0.04), W - 0.1, 0.92, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="white", ec=REF, lw=0.6))
    ax.plot([4.55, 4.55], [0.16, 0.84], color=REF, lw=0.6)
    b, n = "bold", "normal"
    rows = [[("Use ", INK, n), ("/CheapestLunch", OURS, b), (" to optimize ", INK, n), ("<task_name>", INK, b)],
            [("using fixed ", INK, n), ("<campaign resources>", INK, b), (". Objective is to ", INK, n),
             ("<optimization_target>", INK, b), (",", INK, n)],
            [("where the previous best record is ", INK, n), ("<previous_best>", LIT, b), (".", INK, n)]]
    for i, row in enumerate(rows):
        _run(ax, 0.25, 0.7 - 0.22 * i, row)
    res = [[("Campaign resources", INK, b)], [("Time  ", INK, n), ("24 h", INK, n)],
           [("Compute  ", INK, n), ("32 CPUs, 32 GB RAM", INK, n)], [("API budget  ", INK, n), ("US$100", INK, n)]]
    for i, row in enumerate(res):
        _run(ax, 4.75, 0.74 - 0.19 * i, row)


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=Path("benchmark/figures/fig6/fig6_paper"))
    a = p.parse_args(argv)
    phdstyle.use()
    fig = plt.figure(figsize=(W, H))

    def inches(x, y, w, h, **kw):
        return fig.add_axes((x / W, y / H, w / W, h / H), **kw)

    axa = inches(0, H - 1.0, W, 0.8)
    prompt(axa)
    lit, run, ref = load(a.data)
    wl, wr, gap, h = 0.85, 1.95, 0.1, 1.25
    firsts = []
    for (key, name, goal, label, scale, fmt), (x, y) in zip(
            TASKS, [(0.55, 2.8), (4.25, 2.8), (0.55, 0.65), (4.25, 0.65)], strict=True):
        axl = inches(x, y, wl, h)
        axr = inches(x + wl + gap, y, wr, h, sharey=axl)
        task(axl, axr, lit[key], run[key], ref[key], label, scale, key == "TET14",
             fmt.format(ref[key]).replace("-", "−"))
        for s, dy, wt in ((name, 17, "bold"), (goal, 6, "normal")):
            axl.annotate(s, (0, 1), xycoords="axes fraction", xytext=(0, dy), textcoords="offset points",
                         va="bottom", fontweight=wt)
        firsts.append(axl)
    fig.legend(handles=[Line2D([], [], color=LIT, lw=LW, marker="o", ms=MS, label="Literature"),
                        Line2D([], [], color=OURS, lw=LW, label="Cheapest Lunch"),
                        Line2D([], [], color=LIT, lw=0.7, ls=(0, (3, 2)), label="Previous best")],
               loc="lower center", bbox_to_anchor=(0.5, 0), ncols=3, frameon=False)
    fig._phd_letters = [(axa, axa.set_title("a", loc="left", fontsize=SIZE, fontweight="bold", pad=0)),  # type: ignore[attr-defined]
                        (firsts[0], firsts[0].set_title("b", loc="left", fontsize=SIZE, fontweight="bold",
                                                        pad=17))]
    # Helvetica's subset has no fi ligature glyph, so the PDF would drop it.
    for t in fig.findobj(plt.Text):
        t.set_fontfeatures(["-liga"])
    phdstyle.save(fig, a.out)
    print(f"wrote {a.out} (.svg, .pdf and .png)")


if __name__ == "__main__":
    main()
