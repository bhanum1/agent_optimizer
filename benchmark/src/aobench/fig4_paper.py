"""Figure 4 of the paper: what the variable descriptions (the grey box) change.

  python -m aobench.fig4_paper --out benchmark/figures/fig4/fig4_paper

House style (phdstyle), except that this figure is mostly text: panel a is a cartoon and panel c
is read through its labels and three quoted decisions, so both carry text the other figures would
not. Black box is the secondary (teal) and grey box the primary (violet) in every panel: the
cartoon's cards, the bars and the embedding's points.

(a) The same request seen two ways: as anonymous columns x1..x3 -> y (black box) or as named
    chemistry (grey box), and the kind of plan each one leads the agent to.
(b) Acceleration factor over random search to a top-1% candidate, per task, for the best
    baseline and the two agent arms (aobench.fig4a).
(c) t-SNE of the agent's decision-log windows over four tasks (aobench.reasoning_embed). The
    black-box runs of every task share one cloud, labelled Optimization: their reasoning is about
    the optimizer, the same on every task. The grey-box runs split off into one cluster per task,
    labelled by task: their reasoning is about the domain. Three decisions are traced across the
    map as observe, reason and design, quoted verbatim beside it: a black-box MOF decision stays
    in the optimization cloud; in a grey-box MOF and a grey-box Mixtures decision the first two
    steps sit in the task's cluster and the design moves into the optimization cloud. The two
    headings on the right are the panel's legend.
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
from matplotlib import patheffects  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge  # noqa: E402

from . import fig4a  # noqa: E402

TSNE = Path("benchmark/runs/reasoning_embed/decisions_4tasks_w128_s64/windows.csv")
INK, REF = phdstyle.neutral["text"], phdstyle.neutral["reference"]
BLACK, GREY = fig4a.ARMS["blackbox"][1], fig4a.ARMS["graybox"][1]
F = phdstyle.palette["fonts"]
SIZE = F["size"]  # one size for all text; only the panel letters are bold
TASK_NAMES = {"mix_1": "Mixtures", "mat_5": "MOFs", "sup": "Superconductors", "rct_1": "Reactions"}
W, H = phdstyle.figsize("double", 1)[0], 6.45  # inches; the axes below are placed in inches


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


def _tab(ax, x, y, text, accent):
    """A card's name, set into its top border so it reads as the heading of what the card holds."""
    ax.text(x, y, text, ha="left", va="center",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec=accent, lw=0.8))


def _lane(ax, y0, y1, w, title, sub, inputs, output, accent, plan):
    """One setting, in inches: a card (name, inputs fanning into f, output), the agent, its plan."""
    yc = (y0 + y1) / 2
    x0, x1 = 0.17, 2.5  # the card
    _box(ax, x0, y0, x1, y1, "white", accent)  # white: text never sits on a coloured fill
    _tab(ax, x0 + 0.1, y1, title, accent)
    ax.text(x0 + 0.09, yc, sub, ha="left", va="center", linespacing=1.15)
    xr, xf, fw = 1.5, 1.72, 0.2  # right edge of the inputs, f's box
    for k, name in enumerate(inputs):
        y = yc + 0.15 * (1 - k)
        ax.text(xr, y, name, ha="right", va="center")
        ax.plot([xr + 0.04, xf - 0.01], [y, yc + 0.04 * (1 - k)], color=INK, lw=0.6)
    _box(ax, xf, yc - 0.09, xf + fw, yc + 0.09, "white", INK, r=0.03)
    ax.text(xf + fw / 2, yc, "$f$", ha="center", va="center", fontsize=SIZE)
    _arrow(ax, xf + fw, yc, xf + fw + 0.12, yc)
    ax.text(xf + fw + 0.15, yc, output, ha="left", va="center", linespacing=1.1)
    _robot(ax, x1 + 0.17, yc - 0.01, accent, s=0.9)
    _box(ax, x1 + 0.33, y0, w, y1, "white", accent)
    _tab(ax, x1 + 0.43, y1, "Agent's plan", accent)
    ax.text((x1 + 0.33 + w) / 2, yc - 0.05, plan, ha="center", va="center", linespacing=1.2)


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
    gap, bot = 0.16, 0.0
    mid = (top - 0.16 + bot) / 2
    lanes = [((mid + gap / 2, top - 0.16), "Black box", "What an\noptimizer sees", ["$x_1$", "$x_2$", "$x_3$"],
              "$y$", BLACK, "Columns correlate:\ncompress them,\nfit a GP."),
             ((bot, mid - gap / 2), "Grey box", "What a\nchemist sees", ["Metal node", "Pore size", "Density"],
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
# t-SNE's orientation is arbitrary. Turned by this much, the optimization cloud sits left and the
# MOF cluster on its right, with the decisions' text beside it.
ROTATE = 65.0
# Three decisions, each as observe, reason and design: (window id, step, excerpt, verbatim, cut
# with "…"), keyed by grey box. Black box, MOFs (run-9bffbc859e4f, block 2): every step stays in
# the shared optimization cloud. Grey box, MOFs (run-af99abd5adff, block 2) and Mixtures
# (run-71d1961805fb, block 4): the observation and the question sit in the task's cluster and the
# design moves into the optimization cloud, as the chemistry picks the question and the optimizer
# answers it.
CHAINS = {
    False: [("One MOF decision", [
        ("89", "Observe", ("In rank-normal/PCA feature space, y correlates with PC1 (Spearman -0.67, p=0.001) and "
                           "PC0 (+0.41).")),
        ("87", "Reason", ("Can a reduced-feature surrogate (linear trend + local GP in PC space) find candidates "
                          "better than the outlying incumbent …?")),
        ("93", "Design", "pool GP-EI on transformed PCs with a TuRBO-like trust region around the incumbent."),
    ])],
    True: [("One MOF decision", [
        ("288", "Observe", "The prior region (Df 3.3–5, Di 4.5–7) produced the best point … and 3 of the top 4."),
        ("286", "Reason", ("Can a surrogate built from geometry and chemistry features find MOFs that beat the "
                           "incumbent …?")),
        ("294", "Design", "a numpy/scipy GP (Matern-5/2 …) on the 23-feature domain subset."),
    ]), ("One Mixtures decision", [
        ("1035", "Observe", ("I extended the literature pure-viscosity table …: amines (diethylamine 0.32, "
                             "propylamines 0.36), C5/C6 esters …")),
        ("1030", "Reason", ("Can a model-guided search with the literature prior, extended to most components, "
                            "find pool entries below 0.434 cP?")),
        ("1041", "Design", ("xi 0, because the incumbent margin matters and EI already explores through the "
                            "posterior sd.")),
    ])],
}
# Where each step's number sits from its point, in points, clear of the arrows and the other numbers.
BADGE_AT = {"89": (0, 10), "87": (-10, 0), "93": (9, -7), "288": (10, -2), "286": (-2, 10), "294": (0, 10),
            "1035": (10, 4), "1030": (-10, 2), "1041": (9, 5)}
# Each arrow bends this way, keyed by the window it leaves; the black-box chain doubles back on
# itself, so its legs bend the other way, around the Optimization label instead of across each other.
BEND = {"89": 0.3, "87": 0.3}
HEADINGS = {False: "Black box: domain-agnostic reasoning", True: "Grey box: domain-specific reasoning"}


def _quote(head, quote, wrap):
    """A step's text: its name, then the quote, wrapped as one paragraph."""
    return textwrap.fill(f"{head}: \u201c{quote}\u201d", wrap)


def _badge(ax, x, y, n, col, **kw):
    """A step number in a white circle, as on the map."""
    ax.text(x, y, str(n), ha="center", va="center", fontsize=SIZE,
            bbox={"boxstyle": "circle,pad=0.18", "fc": "white", "ec": col, "lw": 0.9}, **kw)


def embedding(frame, ax, table: Path):
    """The scatter on `ax`, its regions named on it and one grey-box decision traced across it;
    the legend, the decision's steps and one black-box sentence right of it, on `frame`, an axes in
    inches over the whole row."""
    with open(table) as f:
        rows = list(csv.DictReader(f))
    by_id = {r["id"]: i for i, r in enumerate(rows)}
    xy = np.array([[float(r["tsne1"]), float(r["tsne2"])] for r in rows])
    th = np.radians(ROTATE)
    xy = (xy - xy.mean(0)) @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    grey = np.array([r["condition"] == "domain-context" for r in rows])
    ax.scatter(*xy[~grey].T, s=2.2, color=BLACK, alpha=0.5, lw=0, zorder=2, rasterized=True)
    ax.scatter(*xy[grey].T, s=2.2, color=GREY, alpha=0.5, lw=0, zorder=3, rasterized=True)
    ax.margins(0.01)  # the region labels sit outside the points, so no padding is needed for them
    ax.set_aspect("equal", adjustable="box", anchor="W")
    ax.set_axis_off()
    ax.apply_aspect()
    halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]

    # Regions: the black-box cloud is optimization, whatever the task; each grey-box cluster is
    # named by its task, above it or, for the two at the bottom of the map, below it.
    centre = xy[~grey].mean(0)
    ax.text(*centre, "Optimization", ha="center", va="center", fontsize=SIZE, zorder=8,
            path_effects=halo)
    for task, name in TASK_NAMES.items():
        pts = xy[grey & np.array([r["task"] == task for r in rows])]
        lo, hi = np.percentile(pts[:, 1], [3, 97])
        below = task in ("mix_1", "rct_1")
        ax.text(np.median(pts[:, 0]), lo - 3 if below else hi + 3, name, ha="center",
                va="top" if below else "bottom", fontsize=SIZE, zorder=8, path_effects=halo)

    # The decisions on the map: their windows as dots joined by arrows, each numbered beside its dot.
    for gb, chains in CHAINS.items():
        col = GREY if gb else BLACK
        for _, chain in chains:
            steps = [xy[by_id[wid]] for wid, *_ in chain]
            for (wid, *_), p0, p1 in zip(chain, steps, steps[1:]):
                ax.add_patch(FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle="-|>", mutation_scale=6, color=col,
                                             lw=1.0, shrinkA=3, shrinkB=3, zorder=6,
                                             connectionstyle=f"arc3,rad={BEND.get(wid, -0.25)}"))
            for n, ((wid, *_), p) in enumerate(zip(chain, steps), 1):
                ax.plot(*p, "o", ms=3.5, color=col, mec="white", mew=0.6, zorder=7)
                ax.annotate(str(n), tuple(p), xytext=BADGE_AT[wid], textcoords="offset points", ha="center",
                            va="center", fontsize=SIZE, zorder=8,
                            bbox={"boxstyle": "circle,pad=0.18", "fc": "white", "ec": col, "lw": 0.9})

    # Beside the map, black box above grey box: each heading (with its dot, the panel's legend), then
    # its decisions step by step. Parts are placed by their depth below the block's top.
    fh = frame.get_ylim()[1]
    renderer, dpi = frame.figure.canvas.get_renderer(), frame.figure.dpi  # type: ignore[attr-defined]
    x = ax.get_position().x1 * W + 0.25
    wrap = int(min(W - x - 0.15, 3.9) / 0.055)  # a column of text, not a line across the page

    def height(text):
        return text.get_window_extent(renderer).height / dpi

    blocks = []
    for gb, chains in CHAINS.items():
        col = GREY if gb else BLACK
        t = frame.text(x + 0.12, 0, HEADINGS[gb], ha="left", va="top", fontsize=SIZE)
        (dot,) = frame.plot([x + 0.04], [0], "o", ms=4.5, color=col, clip_on=False)
        parts, d = [(t, 0.0, 0.12), (dot, 0.065, 0.04)], 0.22
        for title, chain in chains:
            parts.append((frame.text(x, 0, title, ha="left", va="top"), d, 0.0))
            d += 0.17
            for n, (_, step, quote) in enumerate(chain, 1):
                body = frame.text(x + 0.17, 0, _quote(step, quote, wrap), ha="left", va="top",
                                  linespacing=1.2)
                parts += [(body, d, 0.17), ((n, col), d + 0.055, 0.06)]
                d += height(body) + 0.06
            d += 0.06
        blocks.append((parts, d - 0.12))

    gap = 0.3
    y = (fh + sum(h for _, h in blocks) + gap) / 2
    for parts, h in blocks:
        for art, d, dx in parts:
            if isinstance(art, tuple):
                _badge(frame, x + dx, y - d, *art)
            elif isinstance(art, Line2D):
                art.set_data([x + dx], [y - d])
            else:
                art.set_position((x + dx, y - d))
        y -= h + gap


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

    # Row 1: the cartoon beside the bars, their tops level; row 2: the embedding, the decision's
    # steps beside it.
    top, wa, ha = 6.2, 3.85, 1.62
    axa = inches(0.02, top - ha, wa, ha)
    axb = inches(4.85, top - 1.45, W - 4.9, 1.45)
    hc = 4.2
    frame = inches(0, 0, W, hc)
    frame.set(xlim=(0, W), ylim=(0, hc))
    frame.set_axis_off()
    axc = inches(0.15, 0.22, 4.2, hc - 0.5)

    cartoon(axa, wa, ha)
    data, _ = fig4a.collect(a.results, a.pool)
    bars(axb, data)
    embedding(frame, axc, a.tsne)

    size = F["size"]
    fig._phd_letters = [(ax, ax.set_title(k, loc="left", fontsize=size, fontweight="bold"))  # type: ignore[attr-defined]
                        for k, ax in (("a", axa), ("b", axb), ("c", frame))]
    phdstyle.save(fig, a.out)
    print(f"wrote {a.out} (.svg, .pdf and .png)")


if __name__ == "__main__":
    main()
