"""Figure 4 of the paper: what the variable descriptions (the grey box) change.

  python -m aobench.fig4_paper --out benchmark/figures/fig4/fig4_paper

House style (phdstyle), except that this figure is mostly text: panel a is a cartoon and panel c
is read through its callouts, so both carry text the other figures would not. Black box is the
secondary (teal) and grey box the primary (violet) in every panel: the cartoon's cards, the bars
and the embedding's points.

(a) The same request seen two ways: as anonymous columns x1..x3 -> y (black box) or as named
    chemistry (grey box), and the kind of plan each one leads the agent to.
(b) Acceleration factor over random search to a top-1% candidate, per task, for the best
    baseline and the two agent arms (aobench.fig4a).
(c) t-SNE of the agent's decision-log windows over four tasks (aobench.reasoning_embed). The
    black-box runs of every task share one cloud: their reasoning is about the optimizer, the
    same on every task. The grey-box runs split off into one cluster per task: their reasoning
    is about the domain. Callouts quote single windows verbatim, one black-box and one grey-box
    window per task.
"""
from __future__ import annotations

import argparse
import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import phdstyle  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge  # noqa: E402

from . import fig4a  # noqa: E402

TSNE = Path("benchmark/runs/reasoning_embed/decisions_4tasks_w128_s64/windows.csv")
INK, REF = phdstyle.neutral["text"], phdstyle.neutral["reference"]
BLACK, GREY = fig4a.ARMS["blackbox"][1], fig4a.ARMS["graybox"][1]
F = phdstyle.palette["fonts"]
SIZE, LABEL = F["size"], F["label_size"]
BOLD = dict(fontweight="bold")
TASK_NAMES = {"mix_1": "Mixtures", "mat_5": "MOFs", "sup": "Superconductors", "rct_1": "Reactions"}
W, H = phdstyle.figsize("double", 1)[0], 4.95  # inches; the axes below are placed in inches


def tint(colour: str, f: float) -> str:
    """`colour` mixed with white: f = 1 is the colour itself."""
    r, g, b = to_rgb(colour)
    return to_hex((f * r + 1 - f, f * g + 1 - f, f * b + 1 - f))


# ---------------------------------------------------------------- a: the cartoon
def _person(ax, x, y, s=1.0):
    ax.add_patch(Circle((x, y + 0.085 * s), 0.05 * s, color=INK, lw=0))
    ax.add_patch(Wedge((x, y - 0.035 * s), 0.085 * s, 0, 180, color=INK, lw=0))


def _robot(ax, x, y, c, s=1.0):
    ax.add_patch(FancyBboxPatch((x - 0.075 * s, y - 0.055 * s), 0.15 * s, 0.11 * s,
                                boxstyle="round,pad=0,rounding_size=0.025", fc="white", ec=c, lw=1.0))
    for dx in (-0.032, 0.032):
        ax.add_patch(Circle((x + dx * s, y + 0.008 * s), 0.013 * s, color=c, lw=0))
    ax.plot([x, x], [y + 0.055 * s, y + 0.09 * s], color=c, lw=0.9)
    ax.add_patch(Circle((x, y + 0.1 * s), 0.014 * s, color=c, lw=0))


def _box(ax, x0, y0, x1, y1, fc, ec, r=0.05, lw=0.8):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))


def _arrow(ax, x0, y0, x1, y1, c=INK, lw=0.8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=5, color=c, lw=lw,
                                 shrinkA=0, shrinkB=0))


def _lane(ax, y0, y1, w, title, sub, inputs, output, accent, plan):
    """One setting, in inches: a card (name, inputs fanning into f, output), the agent, its plan."""
    yc = (y0 + y1) / 2
    x0, x1 = 0.17, 2.72  # the card
    _box(ax, x0, y0, x1, y1, tint(accent, 0.12), accent)
    ax.text(x0 + 0.09, yc + 0.02, title, ha="left", va="bottom", fontsize=LABEL, **BOLD)
    ax.text(x0 + 0.09, yc - 0.01, sub, ha="left", va="top")
    xr, xf, fw = 1.73, 1.95, 0.2  # right edge of the inputs, f's box
    for k, name in enumerate(inputs):
        y = yc + 0.15 * (1 - k)
        ax.text(xr, y, name, ha="right", va="center")
        ax.plot([xr + 0.04, xf - 0.01], [y, yc + 0.04 * (1 - k)], color=INK, lw=0.6)
    _box(ax, xf, yc - 0.09, xf + fw, yc + 0.09, "white", INK, r=0.03)
    ax.text(xf + fw / 2, yc, "$f$", ha="center", va="center", fontsize=LABEL)
    _arrow(ax, xf + fw, yc, xf + fw + 0.12, yc)
    ax.text(xf + fw + 0.15, yc, output, ha="left", va="center", linespacing=1.1)
    _robot(ax, x1 + 0.17, yc - 0.01, accent, s=0.9)
    _box(ax, x1 + 0.33, y0 + 0.02, w, y1 - 0.02, "white", accent)
    ax.text((x1 + 0.33 + w) / 2, yc, plan, ha="center", va="center", style="italic", linespacing=1.2)


def cartoon(ax, w, h):
    """Panel a on an axes `w` by `h` inches: the request across the top, forking into the two
    settings below it, one lane each."""
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.set_axis_off()
    top = h - 0.3
    _person(ax, 0.08, top + 0.13, s=0.9)
    _box(ax, 0.25, top, w, h, "white", INK)
    ax.text((0.25 + w) / 2, (top + h) / 2, "Find the MOF with the highest CO$_2$ uptake in 100 evaluations.",
            ha="center", va="center")
    gap, bot = 0.08, 0.0
    mid = (top - 0.1 + bot) / 2
    lanes = [((mid + gap / 2, top - 0.1), "Black box", "what an optimizer sees", ["$x_1$", "$x_2$", "$x_3$"],
              "$y$", BLACK, "Columns correlate:\ncompress them,\nfit a GP."),
             ((bot, mid - gap / 2), "Grey box", "what a chemist sees", ["Metal node", "Pore size", "Density"],
              "CO$_2$\nuptake", GREY, "Mg/Ca/Sr nodes\nbind CO$_2$: search\nthose first.")]
    ax.plot([0.08, 0.08], [top, (lanes[1][0][0] + lanes[1][0][1]) / 2], color=INK, lw=0.6)
    for (y0, y1), *rest in lanes:
        _arrow(ax, 0.08, (y0 + y1) / 2, 0.16, (y0 + y1) / 2, lw=0.6)
        _lane(ax, y0, y1, w, *rest)


# ---------------------------------------------------------------- b: the bars
def bars(ax, data):
    fig4a.bars(ax, data)
    # Named as in c; "Superconductors" broken to fit its slot.
    ax.set_xticklabels([TASK_NAMES[t].replace("Superconductors", "Super-\nconductors") for t in data],
                       linespacing=1.1, va="top")
    labels = {"baseline": "Best baseline", "blackbox": "Black box", "graybox": "Grey box"}
    handles, names = ax.get_legend_handles_labels()
    by_name = {n: h for h, n in zip(handles, names)}
    ax.legend([by_name[fig4a.ARMS[k][0]] for k in labels], list(labels.values()), loc="lower center",
              bbox_to_anchor=(0.55, 1.0), ncols=3, handlelength=1.0, columnspacing=1.0)


# ---------------------------------------------------------------- c: the embedding
# t-SNE's orientation is arbitrary. Turned by this much, the black-box cloud sits left, beside its
# quotes, and the grey-box clusters ring it on the right, beside theirs, so no leader crosses the map.
ROTATE = 65.0
# Callouts: window id in windows.csv and its excerpt, verbatim, cut with "…". One black-box window
# per task from the shared cloud, at heights that keep their leaders apart; one grey-box window
# per task cluster.
CALLOUTS = [
    ("148", ("In rank-normal units the 784 family's x100 sits 0.34 from the 529 family's, so the GP is "
             "uncertain there.")),
    ("1637", "The GP lengthscale is 2.0, so this is one region."),
    ("606", "The pool is ordered in series of near-identical rows with gradual feature drift."),
    ("1225", "Is -100 a hard cap, and do the top points sit in an interaction hotspot that the GP misses?"),
    ("1006", ("almost every pair contains a \"hub\" component (an alcohol such as propanol, butanol, "
              "pentanol or heptanol, or water).")),
    ("1379", "probably none, because 100% is a hard physical ceiling."),
    ("1877", ("Do the closest chemical relatives of the new best point, 19039 (Hg-Tl-Ba-Ca-Cu-O, 137.4 K) "
              "… go above 137.4 K?")),
    ("467", ("uptake is driven by strong binding sites/small pores (Df ~4-7 Å) and polar chemistry … "
             "not by large surface area")),
]
HEADINGS = {False: "Black box: domain-agnostic reasoning", True: "Grey box: domain-specific reasoning"}
WRAP = 50  # characters a line in a callout, about the width of a column at 7 pt


def embedding(frame, ax, table: Path):
    """The scatter on `ax`; each condition's heading and callouts in a column of `frame` (an axes
    in inches over the whole row), black box left of the scatter and grey box right of it."""
    with open(table) as f:
        rows = list(csv.DictReader(f))
    by_id = {r["id"]: i for i, r in enumerate(rows)}
    xy = np.array([[float(r["tsne1"]), float(r["tsne2"])] for r in rows])
    th = np.radians(ROTATE)
    xy = (xy - xy.mean(0)) @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    grey = np.array([r["condition"] == "domain-context" for r in rows])
    ax.scatter(*xy[~grey].T, s=2.2, color=BLACK, alpha=0.55, lw=0, zorder=2, rasterized=True)
    ax.scatter(*xy[grey].T, s=2.2, color=GREY, alpha=0.55, lw=0, zorder=3, rasterized=True)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()

    fh = frame.get_ylim()[1]
    fig = frame.figure
    renderer, dpi = fig.canvas.get_renderer(), fig.dpi  # type: ignore[attr-defined]
    edge = {False: ax.get_position().x0 * W - 0.12, True: ax.get_position().x1 * W + 0.12}
    for gb in (False, True):
        col, ha = (GREY, "left") if gb else (BLACK, "right")
        x = edge[gb]
        # The heading's dot is the panel's legend.
        head = frame.text(x + (0.1 if gb else 0), fh, HEADINGS[gb], ha=ha, va="top", fontsize=LABEL, **BOLD)
        x0 = head.get_window_extent(renderer).x0 / dpi
        frame.plot([x0 - 0.1 if not gb else x + 0.03], [fh - 0.065], "o", ms=4.5, color=col, clip_on=False)
        mine = [(wid, q) for wid, q in CALLOUTS if grey[by_id[wid]] == gb]
        # Each callout halfway between its point's height and an even share of the column, pushed
        # down to clear the one above and up to clear the bottom: the leaders stay apart and the
        # column stays filled.
        ax.apply_aspect()
        level = {wid: ax.transData.transform(xy[by_id[wid]])[1] / dpi + 0.06 for wid, _ in mine}
        mine.sort(key=lambda c: -level[c[0]])
        for k, (wid, _) in enumerate(mine):
            level[wid] = (level[wid] + fh - 0.27 - k * (fh - 0.3) / len(mine)) / 2
        blocks = []
        for wid, quote in mine:
            i = by_id[wid]
            ax.plot(*xy[i], "o", ms=4.2, mfc="white", mec=col, mew=1.0, zorder=6)
            name = ax.annotate(TASK_NAMES[rows[i]["task"]], xy=tuple(xy[i]), xytext=(x, 0),
                               textcoords=frame.transData, ha=ha, va="top", zorder=7, annotation_clip=False,
                               **BOLD, arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=1.5,
                                                       shrinkB=2.5, relpos=(0.0 if gb else 1.0, 0.5)))
            body = frame.text(x, 0, textwrap.fill(f"\u201c{quote}\u201d", WRAP), ha=ha, va="top",
                              style="italic", linespacing=1.15, multialignment="left")
            blocks.append((wid, name, body, 0.13 + body.get_window_extent(renderer).height / dpi))
        ys, gap = [], 0.1
        for k, (wid, *_, h) in enumerate(blocks):
            ys.append(min(level[wid], fh - 0.27, ys[-1] - blocks[k - 1][3] - gap if ys else fh))
        for k in range(len(blocks) - 1, -1, -1):
            floor = ys[k + 1] + blocks[k][3] + gap if k + 1 < len(blocks) else blocks[k][3] + 0.02
            ys[k] = max(ys[k], floor)
        for y, (_, name, body, _) in zip(ys, blocks):
            name.set_position((x, y))
            body.set_position((x, y - 0.13))


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--results", type=Path, default=Path("benchmark/graybox"))
    p.add_argument("--pool", type=Path, default=Path("benchmark/graybox/pool"))
    p.add_argument("--tsne", type=Path, default=TSNE)
    p.add_argument("--out", type=Path, default=Path("benchmark/figures/fig4/fig4_paper"))
    a = p.parse_args(argv)
    phdstyle.use()

    fig = plt.figure(figsize=(W, H))

    def inches(x, y, w, h):
        return fig.add_axes((x / W, y / H, w / W, h / H))

    # Row 1: the cartoon beside the bars, their tops level; row 2: the embedding, a column of
    # callouts either side of it.
    top, wa, ha = 4.7, 4.3, 1.62
    axa = inches(0.02, top - ha, wa, ha)
    axb = inches(4.92, top - 1.3, W - 4.98, 1.3)
    hc = 2.85
    frame = inches(0, 0, W, hc)
    frame.set(xlim=(0, W), ylim=(0, hc))
    frame.set_axis_off()
    axc = inches(2.55, 0.02, 2.1, hc - 0.3)

    cartoon(axa, wa, ha)
    data, _ = fig4a.collect(a.results, a.pool)
    bars(axb, data)
    embedding(frame, axc, a.tsne)

    size = F["letter_size"]
    fig._phd_letters = [(ax, ax.set_title(k, loc="left", fontsize=size, fontweight="bold"))  # type: ignore[attr-defined]
                        for k, ax in (("a", axa), ("b", axb), ("c", frame))]
    phdstyle.save(fig, a.out)
    print(f"wrote {a.out} (.svg, .pdf and .png)")


if __name__ == "__main__":
    main()
