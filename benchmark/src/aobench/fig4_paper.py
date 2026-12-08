"""Figure 4 of the paper: what the variable descriptions (the grey box) change.

  python -m aobench.fig4_paper --out benchmark/figures/fig4/fig4_paper

House style (phdstyle), except that this figure is mostly text: panel a is a cartoon and panel c
is read through its labels and one quoted decision, so both carry text the other figures would
not. Black box is the secondary (teal) and grey box the primary (violet) in every panel: the
cartoon's cards, the bars and the embedding's points.

(a) The same request seen two ways: as anonymous columns x1..x3 -> y (black box) or as named
    chemistry (grey box), and the kind of plan each one leads the agent to.
(b) Acceleration factor over random search to a top-1% candidate, per task, for the best
    baseline and the two agent arms (aobench.fig4a).
(c) t-SNE of the agent's decision-log windows over four tasks (aobench.reasoning_embed). The
    black-box runs of every task share one cloud, labelled Optimization: their reasoning is about
    the optimizer, the same on every task. The grey-box runs split off into one cluster per task,
    labelled by task: their reasoning is about the domain. One grey-box MOF decision is traced
    across the map as observe, reason and design, quoted verbatim beside it: the first two steps
    sit in the MOF cluster, the design in the optimization cloud. One black-box sentence, from a
    Mixtures run, is quoted under it. The two headings on the right are the panel's legend.
"""
from __future__ import annotations

import argparse
import csv
import itertools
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
SIZE, LABEL = F["size"], F["label_size"]
BOLD = dict(fontweight="bold")
TASK_NAMES = {"mix_1": "Mixtures", "mat_5": "MOFs", "sup": "Superconductors", "rct_1": "Reactions"}
W, H = phdstyle.figsize("double", 1)[0], 5.35  # inches; the axes below are placed in inches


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
    x0, x1 = 0.17, 2.5  # the card
    _box(ax, x0, y0, x1, y1, tint(accent, 0.12), accent)
    ax.text(x0 + 0.09, yc + 0.03, title, ha="left", va="bottom", fontsize=LABEL, **BOLD)
    ax.text(x0 + 0.09, yc - 0.01, sub, ha="left", va="top", linespacing=1.15)
    xr, xf, fw = 1.5, 1.72, 0.2  # right edge of the inputs, f's box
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
    lanes = [((mid + gap / 2, top - 0.1), "Black box", "what an\noptimizer sees", ["$x_1$", "$x_2$", "$x_3$"],
              "$y$", BLACK, "Columns correlate:\ncompress them,\nfit a GP."),
             ((bot, mid - gap / 2), "Grey box", "what a\nchemist sees", ["Metal node", "Pore size", "Density"],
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
# MOF cluster on its right, so the chain runs right to left, with its text beside it.
ROTATE = 65.0
# One grey-box decision on MOFs (run-af99abd5adff, block 2 of decisions.md), as observe, reason and
# design: (window id, step, excerpt, verbatim, cut with "…"). The first two windows sit in the MOF
# cluster and the design window in the optimization cloud: the chemistry picks the question, the
# optimizer answers it.
CHAIN = [
    ("288", "Observe", "The prior region (Df 3.3–5, Di 4.5–7) produced the best point … and 3 of the top 4."),
    ("286", "Reason", ("Can a surrogate built from geometry and chemistry features find MOFs that beat the "
                       "incumbent …?")),
    ("294", "Design", "a numpy/scipy GP (Matern-5/2 …) on the 23-feature domain subset."),
]
# One black-box sentence, from the right edge of the shared cloud: (window id, excerpt, verbatim).
BLACK_QUOTE = ("740", "Ridge is comparable but has no uncertainty, so I keep the GP.")
HEADINGS = {False: "Black box: domain-agnostic reasoning", True: "Grey box: domain-specific reasoning"}


def _quote(head, quote, wrap):
    """A step's text: its bold head, then the quote, wrapped as one paragraph."""
    text = textwrap.fill(f"{head}: \u201c{quote}\u201d", wrap)
    return text.replace(f"{head}:", r"$\mathbf{" + head + "}$:", 1)


def _badge(ax, x, y, n, col, **kw):
    """A step number in a white circle, as on the map."""
    ax.text(x, y, str(n), ha="center", va="center", fontsize=SIZE - 1,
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
    ax.set_aspect("equal", adjustable="box", anchor="W")
    ax.set_axis_off()
    ax.apply_aspect()
    halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]

    # Regions: the black-box cloud is optimization, whatever the task; each grey-box cluster is
    # named by its task, above it or, for the two at the bottom of the map, below it.
    centre = xy[~grey].mean(0)
    ax.text(*centre, "Optimization", ha="center", va="center", fontsize=LABEL, zorder=8,
            path_effects=halo, **BOLD)
    for task, name in TASK_NAMES.items():
        pts = xy[grey & np.array([r["task"] == task for r in rows])]
        lo, hi = np.percentile(pts[:, 1], [3, 97])
        below = task in ("mix_1", "rct_1")
        ax.text(np.median(pts[:, 0]), lo - 3 if below else hi + 3, name, ha="center",
                va="top" if below else "bottom", fontsize=LABEL, zorder=8, path_effects=halo, **BOLD)

    # The decision on the map: its windows as dots joined by arrows, each numbered beside its dot
    # (the first two are too close for the numbers to sit on them).
    steps = [xy[by_id[wid]] for wid, *_ in CHAIN]
    for p0, p1 in itertools.pairwise(steps):
        ax.add_patch(FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle="-|>", mutation_scale=6, color=GREY,
                                     lw=1.0, shrinkA=3, shrinkB=3, connectionstyle="arc3,rad=-0.25", zorder=6))
    for n, (p, off) in enumerate(zip(steps, [(10, -2), (-2, 10), (0, 10)]), 1):
        ax.plot(*p, "o", ms=3.5, color=GREY, mec="white", mew=0.6, zorder=7)
        ax.annotate(str(n), tuple(p), xytext=off, textcoords="offset points", ha="center", va="center",
                    fontsize=SIZE - 1, zorder=8,
                    bbox={"boxstyle": "circle,pad=0.18", "fc": "white", "ec": GREY, "lw": 0.9})

    fh = frame.get_ylim()[1]
    fig = frame.figure
    renderer, dpi = fig.canvas.get_renderer(), fig.dpi  # type: ignore[attr-defined]
    x = ax.get_position().x1 * W + 0.25
    wrap = int(min(W - x - 0.25, 3.2) / 0.055)  # a column of text, not a line across the page

    def heading(gb):
        """A condition's dot and heading, which together are the panel's legend."""
        t = frame.text(x + 0.12, 0, HEADINGS[gb], ha="left", va="top", fontsize=LABEL, **BOLD)
        (dot,) = frame.plot([x + 0.04], [0], "o", ms=4.5, color=GREY if gb else BLACK, clip_on=False)
        return [(t, 0.0, 0.12), (dot, 0.065, 0.04)]

    def height(text):
        return text.get_window_extent(renderer).height / dpi

    # Grey box: the decision's steps, level with its first point where they fit.
    grey_parts = heading(True)
    grey_parts.append((frame.text(x, 0, "One MOF decision, step by step", ha="left", va="top", **BOLD),
                       0.2, 0.0))
    dy = 0.38
    for n, (_, step, quote) in enumerate(CHAIN, 1):
        body = frame.text(x + 0.17, 0, _quote(step, quote, wrap), ha="left", va="top", style="italic",
                          linespacing=1.2)
        grey_parts += [(body, dy, 0.17), (n, dy + 0.055, 0.06)]
        dy += height(body) + 0.07
    grey_h = dy - 0.07
    # Black box: one sentence from the shared cloud, its point ringed and joined to it.
    i = by_id[BLACK_QUOTE[0]]
    ax.plot(*xy[i], "o", ms=4.2, mfc="white", mec=BLACK, mew=1.0, zorder=6)
    body = frame.text(x, 0, _quote(TASK_NAMES[rows[i]["task"]], BLACK_QUOTE[1], wrap), ha="left", va="top",
                      style="italic", linespacing=1.2)
    ax.annotate("", xy=tuple(xy[i]), xytext=(0.0, 0.5), textcoords=body,
                arrowprops={"arrowstyle": "-", "color": BLACK, "lw": 0.6, "shrinkA": 2, "shrinkB": 2.5})
    black_parts = [*heading(False), (body, 0.2, 0.0)]
    black_h = 0.2 + height(body)

    top = min(max(ax.transData.transform(steps[0])[1] / dpi + grey_h / 2, grey_h + black_h + 0.4), fh)
    low = min(ax.transData.transform(xy[i])[1] / dpi + black_h / 2, top - grey_h - 0.3)
    for parts, y in ((grey_parts, top), (black_parts, max(low, black_h + 0.02))):
        for art, d, dx in parts:
            if isinstance(art, int):
                _badge(frame, x + dx, y - d, art, GREY)
            elif isinstance(art, Line2D):
                art.set_data([x + dx], [y - d])
            else:
                art.set_position((x + dx, y - d))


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
    top, wa, ha = 5.1, 3.85, 1.62
    axa = inches(0.02, top - ha, wa, ha)
    axb = inches(4.85, top - 1.45, W - 4.9, 1.45)
    hc = 3.1
    frame = inches(0, 0, W, hc)
    frame.set(xlim=(0, W), ylim=(0, hc))
    frame.set_axis_off()
    axc = inches(0.3, 0.02, 3.3, hc - 0.32)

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
