"""Figure 4 of the paper: what the variable descriptions (the grey box) change.

  python -m aobench.fig4_paper --out benchmark/figures/fig4/fig4_paper

MOCKUP. Panel layout and content are a first draft.

Rows, top to bottom: the two settings (a), what that is worth (b), and how the agent's reasoning
differs between them (c). Black box is near-black and grey box amber in every panel -- the
cartoon's cards, the bars and the embedding's points -- with the classical baseline a light grey.

(a) A strip: the same request, seen as anonymous columns x1..x3 -> y (black box) or as named
    chemistry (grey box), and the kind of plan each one leads the agent to.
(b) Acceleration factor over random search to a top-1% candidate, per task, for the best
    baseline and the two agent arms (aobench.fig4a).
(c) t-SNE of the agent's decision-log windows over four tasks (aobench.reasoning_embed): the
    black-box runs of every task share one cloud of optimization language; the grey-box runs
    split off by task. Callouts quote single windows: one black-box, one grey-box per task.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge  # noqa: E402

from . import fig3, fig3d, fig4a  # noqa: E402
from .figures import WIDTH  # noqa: E402

TSNE = Path("benchmark/runs/reasoning_embed/decisions_4tasks_w128_s64/windows.csv")
BLACK = "#222222"      # black box, everywhere
GREY = "#E69F00"       # grey box, everywhere (Okabe-Ito orange)
GREY_INK = "#9A6700"   # the same, dark enough for text
BASE = "#BFC5CC"       # the classical baseline
BRANCH = "#8C8C8C"
CREAM, CREAM_EDGE = "#FBF1D3", "#EBD9A0"
PALE, PALE_EDGE = "#F1F1F1", "#D6D6D6"
TASK_NAMES = {"mix_1": "Mixtures", "mat_5": "MOFs", "sup": "Superconductors", "rct_1": "Reactions"}


# ---------------------------------------------------------------- a: the cartoon strip
def _person(ax, x, y, s=1.0, c="#2B2B2B"):
    ax.add_patch(Circle((x, y + 0.085 * s), 0.05 * s, color=c, lw=0))
    ax.add_patch(Wedge((x, y - 0.035 * s), 0.085 * s, 0, 180, color=c, lw=0))


def _robot(ax, x, y, c, s=1.0):
    ax.add_patch(FancyBboxPatch((x - 0.075 * s, y - 0.055 * s), 0.15 * s, 0.11 * s,
                                boxstyle="round,pad=0,rounding_size=0.025", fc="white", ec=c, lw=1.0))
    for dx in (-0.032, 0.032):
        ax.add_patch(Circle((x + dx * s, y + 0.008 * s), 0.013 * s, color=c, lw=0))
    ax.plot([x, x], [y + 0.055 * s, y + 0.09 * s], color=c, lw=0.9)
    ax.add_patch(Circle((x, y + 0.1 * s), 0.014 * s, color=c, lw=0))


def _box(ax, x0, y0, x1, y1, fc, ec, r=0.06, lw=0.8):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))


def _arrow(ax, x0, y0, x1, y1, c, lw=0.9, ms=6, **kw):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw,
                                 shrinkA=0, shrinkB=0, **kw))


def _lane(ax, x0, x1, y0, y1, title, sub, inputs, output, accent, ink, fc, ec, thought, w):
    """One setting: a card (name, inputs -> f -> output), then the agent and the plan it makes."""
    _box(ax, x0, y0, x1, y1, fc, ec, r=0.05)
    yc = (y0 + y1) / 2
    ax.text(x0 + 0.07, yc + 0.03, title, ha="left", va="bottom", fontsize=6.8, color=ink, **fig3.BOLD)
    ax.text(x0 + 0.07, yc, sub, ha="left", va="top", fontsize=5.4, color="#555555", linespacing=1.1)
    xi = x0 + 0.72
    for k, name in enumerate(inputs):
        ax.text(xi, yc + 0.13 - 0.13 * k, name, ha="left", va="center", fontsize=5.6, color=ink)
    xf = x0 + 1.32
    _arrow(ax, xf - 0.15, yc, xf - 0.03, yc, ink, ms=5)
    _box(ax, xf - 0.01, yc - 0.085, xf + 0.16, yc + 0.085, "white", ink, r=0.035, lw=0.8)
    ax.text(xf + 0.075, yc, "$f$", ha="center", va="center", fontsize=7.4, color=ink)
    _arrow(ax, xf + 0.17, yc, xf + 0.29, yc, ink, ms=5)
    ax.text(xf + 0.32, yc, output, ha="left", va="center", fontsize=5.8, color=ink, linespacing=1.1)
    _robot(ax, x1 + 0.17, yc - 0.01, accent, s=0.85)
    tx0 = x1 + 0.32
    _box(ax, tx0, y0 + 0.03, w - 0.01, y1 - 0.03, "white", accent, r=0.05, lw=0.8)
    ax.text((tx0 + w) / 2, yc, thought, ha="center", va="center", fontsize=5.8, style="italic", linespacing=1.2)


def cartoon(ax, w, h):
    """Panel a, drawn in inches on an axes `w` by `h` inches: the request across the top, forking
    into the two settings below it, one lane each."""
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_axis_off()
    by0 = h - 0.36
    _person(ax, 0.13, by0 + 0.15, s=0.95)
    _box(ax, 0.32, by0, w - 0.01, h - 0.01, "white", "#2B2B2B", r=0.06, lw=0.8)
    ax.text((0.32 + w) / 2, (by0 + h) / 2, "Find the MOF with the highest CO$_2$ uptake in 100 evaluations.",
            ha="center", va="center", fontsize=6.2)
    lx0, lx1, gap, top = 0.12, 2.25, 0.08, by0 - 0.14
    lanes = [((top / 2 + gap / 2, top), "Black box", "what an optimizer\nsees", ["$x_1$", "$x_2$", "$x_3$"], "$y$",
              BLACK, BLACK, PALE, PALE_EDGE, "Columns correlate:\ncompress them,\nfit a GP."),
             ((0.0, top / 2 - gap / 2), "Grey box", "what a chemist\nsees", ["Metal node", "Pore size", "Density"],
              "CO$_2$\nuptake", GREY, GREY_INK, CREAM, CREAM_EDGE, "Mg/Ca/Sr nodes\nbind CO$_2$: search\nthose first.")]
    ax.plot([0.05, 0.05], [by0, top / 4], color="#9A9A9A", lw=0.8, solid_capstyle="butt")
    for (y0, y1), *rest in lanes:
        _arrow(ax, 0.05, (y0 + y1) / 2, lx0 - 0.01, (y0 + y1) / 2, "#9A9A9A", lw=0.8, ms=5)
        _lane(ax, lx0, lx1, y0, y1, *rest, w=w)


# ---------------------------------------------------------------- c: the embedding
# Callouts: window id in windows.csv, side of the scatter, height of its header (axes fraction),
# excerpt (verbatim, cut with "…"). One black-box window from the shared cloud, one grey-box
# window per task cluster.
CALLOUTS = [
    ("113", "left", 1.0, "an ARD Matern GP on the top-k features by |Spearman| … gives LOO rho 0.77"),
    ("1006", "left", 0.5, ("almost every pair contains a \"hub\" component (an alcohol such as propanol, "
                           "butanol, pentanol or heptanol, or water).")),
    ("1379", "left", 0.13, "probably none, because 100% is a hard physical ceiling."),
    ("1877", "right", 0.8, ("Do the closest chemical relatives of the new best point, 19039 (Hg-Tl-Ba-Ca-Cu-O, "
                            "137.4 K) … go above 137.4 K?")),
    ("467", "right", 0.3, ("uptake is driven by strong binding sites/small pores (Df ~4-7 Å) and polar "
                           "chemistry … not by large surface area")),
]


def embedding(ax, table: Path, callouts=CALLOUTS, wrap=44):
    """t-SNE of the decision-log windows, with callouts quoting single windows beside the scatter:
    one black-box window from the cloud every task shares, one grey-box window per task cluster."""
    import textwrap
    rows = list(csv.DictReader(open(table)))
    by_id = {r["id"]: r for r in rows}
    xy = np.array([[float(r["tsne1"]), float(r["tsne2"])] for r in rows])
    grey = np.array([r["condition"] == "domain-context" for r in rows])
    ax.scatter(*xy[~grey].T, s=2.0, color=BLACK, alpha=0.45, lw=0, zorder=2, rasterized=True)
    ax.scatter(*xy[grey].T, s=2.0, color=GREY, alpha=0.75, lw=0, zorder=3, rasterized=True)
    for wid, side, yf, quote in callouts:
        r = by_id[wid]
        gb = r["condition"] == "domain-context"
        col, ink = (GREY, GREY_INK) if gb else (BLACK, BLACK)
        px, py = float(r["tsne1"]), float(r["tsne2"])
        ax.scatter([px], [py], s=14, fc="white", ec=col, lw=0.9, zorder=6)
        x = -0.06 if side == "left" else 1.06
        ha = "right" if side == "left" else "left"
        head = f"{TASK_NAMES[r['task']]}, {'grey' if gb else 'black'} box"
        body = textwrap.fill(f"\u201c{quote}\u201d", wrap)
        ax.annotate(head, xy=(px, py), xytext=(x, yf), textcoords="axes fraction", ha=ha, va="top",
                    fontsize=5.7, color=ink, zorder=7, annotation_clip=False, **fig3.BOLD,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.55, alpha=0.8, shrinkA=1.5, shrinkB=2.5,
                                    relpos=(1.0 if side == "left" else 0.0, 0.5)))
        ax.annotate(body, xy=(x, yf), xycoords="axes fraction", xytext=(0, -7.5), textcoords="offset points",
                    ha=ha, va="top", fontsize=5.5, style="italic", color="#333333", linespacing=1.15,
                    annotation_clip=False, multialignment="left")
    hs = [Line2D([], [], ls="", marker="o", ms=3, color=c) for c in (BLACK, GREY)]
    ax.legend(hs, ["Black box", "Grey box"], loc="upper right", bbox_to_anchor=(1.02, 1.08), frameon=False,
              fontsize=6.0, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.3)
    ax.set_axis_off()
    ax.text(0.5, -0.04, f"t-SNE of {len(rows):,} decision-log windows", transform=ax.transAxes,
            ha="center", va="top", fontsize=5.8, color="#666666")


# ---------------------------------------------------------------- b: the bars
def bars(ax, data):
    """fig4a's panel, in this figure's colours."""
    keep = dict(fig4a.ARMS)
    for k, c in (("baseline", BASE), ("blackbox", BLACK), ("graybox", GREY)):
        name, _, methods = fig4a.ARMS[k]
        fig4a.ARMS[k] = (name, c, methods)
    try:
        fig4a.bars(ax, data)
    finally:
        fig4a.ARMS.clear()
        fig4a.ARMS.update(keep)
    ax.set_ylabel("Speed-up over random search\nto a top-1% candidate  " r"$\uparrow$", fontsize=6.6)
    ax.tick_params(axis="x", labelsize=5.6)
    ax.tick_params(axis="y", labelsize=6.3)
    ax.get_legend().remove()
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=5.6,
              handlelength=0.9, handleheight=0.7, handletextpad=0.3, columnspacing=0.7)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", type=Path, default=Path("benchmark/graybox"))
    p.add_argument("--pool", type=Path, default=Path("benchmark/graybox/pool"))
    p.add_argument("--tsne", type=Path, default=TSNE)
    p.add_argument("--out", type=Path, default=Path("benchmark/figures/fig4/fig4_paper"))
    a = p.parse_args(argv)
    fig3d.style()

    W, H = WIDTH, 4.75
    fig = plt.figure(figsize=(W, H))
    fy = lambda inch: inch / H  # noqa: E731
    fx = lambda inch: inch / W  # noqa: E731
    # Row 1: the cartoon beside the bars; row 2: the embedding, its callouts either side.
    wa, ha = 3.45, 1.75
    axa = fig.add_axes([fx(0.22), fy(2.9), fx(wa), fy(ha)])
    axc = fig.add_axes([fx(4.4), fy(3.2), fx(2.3), fy(1.3)])
    axb = fig.add_axes([fx(2.3), fy(0.25), fx(2.15), fy(2.25)])

    cartoon(axa, wa, ha)
    data, _ = fig4a.collect(a.results, a.pool)
    bars(axc, data)
    embedding(axb, a.tsne)

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    tb = lambda ax: inv.transform(ax.get_tightbbox(r).get_points())  # noqa: E731
    for letter, ax, x in (("a", axa, fx(0.2)), ("b", axc, tb(axc)[0, 0]), ("c", axb, fx(0.2))):
        fig.text(x, tb(ax)[1, 1], letter, fontsize=11, va="top", ha="right", **fig3.BOLD)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(a.out.with_suffix(f".{ext}"), dpi=300)
    print(f"wrote {a.out} (.pdf and .png)")


if __name__ == "__main__":
    main()
