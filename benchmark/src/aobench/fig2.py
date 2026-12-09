"""Figure 2 of the paper: tasks built on common optimizers' failure modes, and how much
each method loses on them.

  python -m aobench.fig2 --runs benchmark/runs/main --agent benchmark/runs/opus_xhigh \
      --seeds 5 --out benchmark/figures/fig2 --extra "opus_high=Opus, high=benchmark/runs/opus_high"

Loss: on each instance (task, seed), how many orders of magnitude a method's final
regret is behind the best method's on that instance (log10 regret minus the lowest
log10 regret of all methods, the agent included).

(a) Each task's landscape: log10(f - f*) on a 2-D slice through the optimum of the
    seed-0 instance (coordinates 1 and 2 vary over the box, the others sit at x*),
    as observed, noise included. The 1% noise is a relative error, so it does not
    show on a log scale; the insets on the noisy tasks zoom into a step of 1e-7
    along one line, where it swamps the change a finite difference would measure.
(b) Each method's loss on each task, mean over seeds +/- one standard error over seeds,
    coloured by loss (lower is better), each cell titled by the kind of method with the
    method itself in parentheses under it, in two blocks two rows high split by a dashed rule: the baselines on the left,
    the planners (the agent, NGOpt, the UCB bandit and RL-DAS) on the right; a short stub
    marks a task the method was best on (loss under 0.15).
(c) The spread of each method's loss over the six tasks (each task's loss its mean over
    seeds), as one dot per task on a line from the best to the worst task with a tick at the
    mean, tied tasks nudged apart vertically, sorted by the worst task
    (--panel-c box draws boxes with whiskers to the best and worst task, violin draws violins,
    and bars gives the mean over tasks +/- one standard error).
(d) Each method's loss against the fraction of the budget spent: at each fraction, its
    log10 regret minus the lowest of all methods' at that fraction, averaged over tasks
    and seeds, each method with a band of one standard error over tasks. (--panel-d profile
    gives instead a performance profile (Dolan & More 2002) of the final losses: the
    fraction of the 30 instances (task, seed) on which each method finished within tau
    orders of magnitude of the best.)

SMAC and Shiwa are left out: CMA-ES beats SMAC on every task. Every method uses seeds
0..N-1 (--seeds). Scores are floored at 1e-8, as in the report.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import phdstyle  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex, to_rgb  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from .figures import METHODS, load  # noqa: E402
from .tasks import SPECS, make_task  # noqa: E402

TASKS = ["ill_conditioned", "ill_conditioned_noisy", "noise_dominated", "plateaus", "few_evals_10d",
         "unstructured_2d"]
SHORT = {
    "ill_conditioned": "Ill-conditioned",
    "ill_conditioned_noisy": "Ill-cond., noisy",
    "noise_dominated": "Noise-dominated",
    "plateaus": "Plateaus",
    "few_evals_10d": "Low budget, 10-D",
    "unstructured_2d": "Unstructured, low budget",
}
LANDSCAPE = {  # function, and its condition number or noise; kappa = condition number
    "ill_conditioned": r"Ellipsoid, $\kappa = 10^6$",
    "ill_conditioned_noisy": r"Ellipsoid, $\kappa = 10^6$, 1% noise",
    "noise_dominated": r"Sphere, 100% noise",
    "plateaus": r"Step ellipsoid, $\kappa = 10^2$",
    "few_evals_10d": r"Sphere, 1% noise",
    "unstructured_2d": r"Gallagher, 101 peaks",
}
OPTIMIZERS = ["lbfgsb", "cobyla", "cma_es", "gpbo"]  # panel b, left block: the baselines
PLANNERS = ["agent", "ngopt", "bandit", "rldas"]  # panel b, right block: methods that switch optimizers during a run
# Panel b's titles: each cell is named for the kind of method, with the method itself in small
# parentheses under it (the method's own name unless SUBTITLE gives another).
KIND = {
    "lbfgsb": "Gradient-Based", "cobyla": "Local Solving", "cma_es": "Evolutionary", "gpbo": "Gaussian",
    "agent": "Cheapest Lunch", "ngopt": "Rule Based", "bandit": "MAB", "rldas": "RL Policy",
}
SUBTITLE = {"bandit": "UCB on Baselines"}
ONLY_CD: list[str] = []  # in panels c and d, not b
METHODS_C = OPTIMIZERS + ONLY_CD + [m for m in PLANNERS if m != "agent"] + ["sobol", "agent"]
AGENT = METHODS["agent"][1]
EXTRA: list[str] = []  # other agent runs, drawn in panels c and d beside the agent (--extra)
INK, GRID, REF = phdstyle.neutral["text"], phdstyle.neutral["grid"], phdstyle.neutral["reference"]
_F = phdstyle.palette["fonts"]
SIZE, LABEL, LETTER = _F["size"], _F["label_size"], _F["letter_size"]
# One scale for panels a and b: both show orders of magnitude above the best value, so a colour
# means the same number of decades in either panel. It is the house sequential map, light (at the
# best) to dark (far behind), truncated so the best end is not paper-white.
SCALE = LinearSegmentedColormap.from_list("scale", plt.get_cmap("phd_sequential")(np.linspace(0.12, 1.0, 256)))
LOSS_CMAP = SCALE
LOSS_NORM = Normalize(0, 10)
# Panel b: this method was the best on this task. The bottom of the scale, so a win is drawn
# in the colour panel a gives the optimum.
BEST = SCALE(0.0)
YMAX = 14.0


def landscape(task_key: str, n: int = 161):
    task = make_task(task_key, seed=0)
    xo = np.asarray(task._problem.optimum.x, dtype=float)
    g = np.linspace(-5, 5, n)
    z = np.empty((n, n))
    for i, b in enumerate(g):
        for j, a in enumerate(g):
            x = xo.copy()
            x[0], x[1] = a, b
            z[i, j] = task.evaluate(x).y - task.f_opt
    return np.log10(np.maximum(z, 1e-8)), xo, task


def noise_inset(ax, task, box=(0.58, 0.15, 0.38, 0.26)):
    """Observed vs true value along a 1e-7 step from a point near the optimum."""
    xo = np.asarray(task._problem.optimum.x, dtype=float)
    x0 = xo + 0.5
    u = np.ones_like(xo) / np.sqrt(len(xo))
    t = np.linspace(0, 1e-7, 40)
    true = np.array([task._problem(x0 + s * u) for s in t]) - task.f_opt
    seen = np.array([task.evaluate(x0 + s * u).y for s in t]) - task.f_opt
    ins = ax.inset_axes(list(box))
    ins.set_facecolor("white")
    ins.plot(t, seen / true[0] - 1, ".", ms=1.6, color=phdstyle.secondary)
    ins.plot(t, true / true[0] - 1, "-", lw=0.9, color=AGENT)
    ins.set_xticks([])
    ins.set_yticks([])
    for s in ins.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.4)
    # Under the inset and right-aligned on its edge: clear of the optimum marker at the centre
    # of every panel, and inside the panel whatever the label's width. White, because down there
    # it sits over the dark end of the scale.
    ax.text(box[0] + box[2], box[1] - 0.025, r"zoom: step $10^{-7}$", transform=ax.transAxes,
            ha="right", va="top", fontsize=SIZE, color="white")


def panel_a(fig, gs):
    axes = []
    for k, t in enumerate(TASKS):
        ax = fig.add_subplot(gs[k])
        z, xo, task = landscape(t)
        lo, hi = np.percentile(z, [1, 99.5])
        ax.imshow(z, origin="lower", extent=(-5, 5, -5, 5), cmap=SCALE, vmin=lo, vmax=hi,
                  interpolation="nearest", rasterized=True)
        ax.plot(xo[0], xo[1], marker="*", ms=7, mfc="white", mec=INK, mew=0.5)
        if t in ("ill_conditioned_noisy", "few_evals_10d"):
            noise_inset(ax, task)
        spec = SPECS[t]
        name = SHORT[t].replace(", low budget", ",\nlow budget") if len(SHORT[t]) > 18 else SHORT[t]
        ax.set_title(f"$\\mathbf{{{k + 1}}}$  {name}", pad=2 + 1.25 * SIZE, fontsize=SIZE, linespacing=1.15)
        ax.text(0.5, 1.015, LANDSCAPE[t], transform=ax.transAxes, ha="center", va="bottom",
                fontsize=SIZE, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.4)
        ax.set_xlabel(f"$d={spec.dim}$, {spec.budget} Evals", fontsize=SIZE, labelpad=2)
        axes.append(ax)
    return axes


def losses(data):
    """method -> (task, seed) array of orders of magnitude behind the best method on that instance."""
    ms = METHODS_C
    L = np.array([[data[t][m][:, -1] for m in ms] for t in TASKS])  # task, method, seed
    loss = L - L.min(1, keepdims=True)
    return {m: loss[:, i, :] for i, m in enumerate(ms)}


def blocks():
    """Panel b's columns: (baseline columns, planner columns), each block two rows high."""
    return -(-len(OPTIMIZERS) // 2), -(-len(PLANNERS) // 2)


def panel_b(fig, gs, loss):
    """Two 2 x 2 blocks: baselines on the left, planners on the right, blank cells kept.
    Returns the axes row by row: the top row's four cells, then the bottom row's."""
    lc, rc = blocks()
    left = OPTIMIZERS + [None] * (2 * lc - len(OPTIMIZERS))
    right = PLANNERS + [None] * (2 * rc - len(PLANNERS))
    cols = list(range(lc)) + list(range(lc + 1, lc + 1 + rc))  # grid column lc is the gap
    # Cell k of a block is row k // (its columns), column k % (its columns).
    cells = [left[:lc] + right[:rc], left[lc:] + right[rc:]]
    axes = []
    x = np.arange(1, len(TASKS) + 1)
    for r, row in enumerate(cells):
        for c, m in enumerate(row):
            ax = fig.add_subplot(gs[r, cols[c]])
            axes.append(ax)
            if m is None:
                ax.axis("off")
                continue
            v = loss[m].mean(1)
            err = loss[m].std(1, ddof=1) / np.sqrt(loss[m].shape[1])  # s.e. over seeds
            agent = m == "agent"
            colours = LOSS_CMAP(LOSS_NORM(v))
            ax.bar(x, v, width=0.72, color=colours, zorder=2)
            best = v < 0.15  # best, or within a rounding of it: a stub, so the win is visible
            ax.bar(x[best], np.full(best.sum(), 0.45), width=0.72, color=BEST, zorder=3)
            ax.errorbar(x, v, yerr=err, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.3,
                        capthick=0.5, zorder=4, clip_on=False)
            ax.set_ylim(0, YMAX)
            ax.set_xlim(0.4, len(TASKS) + 0.6)
            ax.set_yticks([0, 5, 10])
            ax.set_xticks(x)
            ax.tick_params(length=0, pad=1.5, labelsize=6)
            if c not in (0, lc):  # y tick labels on each block's first column only
                ax.set_yticklabels([])
            ax.grid(axis="y", lw=0.3, color=GRID, zorder=0)
            ax.spines["left"].set_visible(False)
            ax.spines["bottom"].set_linewidth(0.5)
            colour = AGENT if agent else INK
            ax.set_title(KIND.get(m, METHODS[m][0]), fontsize=SIZE, pad=11, color=colour,
                         fontweight="bold" if agent else "normal")
            ax.text(0.5, 1.02, f"({SUBTITLE.get(m, METHODS[m][0])})", transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=SIZE, color=AGENT if agent else INK)
    return axes


def panel_c(ax, loss):
    """Each method's loss averaged over tasks, +/- one standard error over tasks (of the per-task
    means over seeds, so it holds both the task-to-task and the seed-to-seed variance)."""
    # Tasks are the sample: each task's loss is its mean over seeds, so its seed-to-seed noise is
    # already shrunk by the number of seeds, and the spread of the task means carries both sources:
    # Var(task mean) = var across tasks + var across seeds / seeds.
    per_task = {m: loss[m].mean(1) for m in METHODS_C}
    T = len(TASKS)
    mean = {m: v.mean() for m, v in per_task.items()}
    se = {m: v.std(ddof=1) / np.sqrt(T) for m, v in per_task.items()}
    order = sorted(METHODS_C, key=mean.get)
    for y, m in enumerate(order):
        agent = m == "agent"
        colour = METHODS[m][1]
        ax.barh(y, mean[m], height=0.66, color=colour, zorder=2)
        ax.errorbar(mean[m], y, xerr=se[m], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.6,
                    capthick=0.6, zorder=3)
        end = mean[m] + se[m]
        ax.text(end + 0.2, y, f"{mean[m]:.1f}", va="center", fontsize=SIZE,
                color=AGENT if agent else INK, fontweight="bold" if agent else "normal")
    labels = [METHODS[m][0] for m in order]
    ax.set_yticks(range(len(order)), labels)
    for lab, m in zip(ax.get_yticklabels(), order):
        if m == "agent":
            lab.set_color(AGENT)
            lab.set_fontweight("bold")
        elif m in EXTRA:
            lab.set_color(METHODS[m][1])
    ax.invert_yaxis()
    ax.set_xlim(0, 11)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", lw=0.3, color=GRID, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Final Log$_{10}$ Regret Ratio")
    return mean, se


PANEL_C = "dots"  # bars (mean over tasks), dots, box or violin (the spread of a method's per-task losses)
TIE = 0.2  # panel c dots: tasks closer than this in loss are nudged apart vertically, so all six show
NUDGE = 0.17  # vertical step between nudged dots, in rows


def _nudge(v):
    """Vertical offsets for dots at losses v: each run of losses closer than TIE is spread
    symmetrically about the row, so ties (several tasks at 0) do not hide each other."""
    order = np.argsort(v)
    off = np.zeros(len(v))
    run = [order[0]]
    for i in list(order[1:]) + [None]:
        if i is not None and v[i] - v[run[-1]] < TIE:
            run.append(i)
            continue
        off[run] = (np.arange(len(run)) - (len(run) - 1) / 2) * NUDGE
        run = [i]
    return off


def panel_c_spread(ax, loss, kind="dots"):
    """The spread of each method's loss over the six tasks (each task's loss its mean over seeds), as
    dots on a best-to-worst line with a tick at the mean, a box (whiskers to the best and worst task)
    or a violin, sorted by the worst task: every method but the agent has a task it loses badly on.
    Six points are too few for quartiles to say much, hence dots by default."""
    per_task = {m: loss[m].mean(1) for m in METHODS_C}
    mean = {m: v.mean() for m, v in per_task.items()}
    se = {m: v.std(ddof=1) / np.sqrt(len(TASKS)) for m, v in per_task.items()}
    order = sorted(METHODS_C, key=lambda m: per_task[m].max())
    data = [per_task[m] for m in order]
    colours = [METHODS[m][1] for m in order]
    ys = np.arange(len(order))
    if kind == "dots":
        for y, v, c in zip(ys, data, colours):
            ax.plot([v.min(), v.max()], [y, y], color=c, lw=0.8, zorder=2)
            ax.scatter(v, y + _nudge(v), s=9, color=c, edgecolor="white", linewidth=0.4, zorder=3)
            ax.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color=INK, lw=1.0, zorder=4)
    elif kind == "box":
        bp = ax.boxplot(data, positions=ys, vert=False, widths=0.6, whis=(0, 100), patch_artist=True,
                        showcaps=True, medianprops=dict(color="white", lw=1.2),
                        whiskerprops=dict(color=INK, lw=0.8), capprops=dict(color=INK, lw=0.8))
        for box, c in zip(bp["boxes"], colours):
            box.set(facecolor=c, edgecolor=c)
    else:
        vp = ax.violinplot(data, positions=ys, vert=False, widths=0.8, showextrema=False, bw_method=0.5)
        for body, c in zip(vp["bodies"], colours):
            body.set(facecolor=c, edgecolor="none", alpha=1)
        for y, v in zip(ys, data):  # median tick and the range, so the worst task still reads
            ax.plot([v.min(), v.max()], [y, y], color=INK, lw=0.6, zorder=3)
            ax.plot([np.median(v)] * 2, [y - 0.18, y + 0.18], color="white", lw=1.4, zorder=4)
    ax.set_yticks(ys, [METHODS[m][0] for m in order])
    for lab, m in zip(ax.get_yticklabels(), order):
        if m == "agent":
            lab.set_color(AGENT)
            lab.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(-0.5, YMAX)
    ax.set_xticks([0, 4, 8, 12])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", lw=0.3, color=GRID, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(r"Final Log$_{10}$ Regret Ratio per Task")
    return mean, se


FRACS = np.linspace(0.01, 1, 100)  # panel d: fractions of each task's budget
BANDS_ALL = True  # panel d: a standard-error band on every method's curve, not just the agent's (--bands agent turns it off)


def anytime_losses(data):
    """method -> (fraction, task) log10 regret ratio after that fraction of the budget, mean over seeds.

    At each fraction, each method's log10 regret on an instance minus the lowest of all methods' at
    the same fraction: the ratio of regrets at equal spend, as panel c's is at the end."""
    out = {m: [] for m in METHODS_C}
    for t in TASKS:
        budget = SPECS[t].budget
        idx = np.ceil(FRACS * budget).astype(int) - 1
        L = np.array([data[t][m][:, idx] for m in METHODS_C])  # method, seed, fraction
        loss = L - L.min(0, keepdims=True)
        for i, m in enumerate(METHODS_C):
            out[m].append(loss[i].mean(0))  # fraction, mean over seeds
    return {m: np.stack(v, axis=1) for m, v in out.items()}  # fraction, task


def panel_d(ax, anytime):
    """Each method's log10 regret ratio against the fraction of the budget spent."""
    order = sorted(METHODS_C, key=lambda m: anytime[m][-1].mean())
    n = anytime["agent"].shape[1]
    ends = []
    for m in reversed(order):  # agent drawn last, on top
        name, colour, _ = METHODS[m]
        agent = m == "agent"
        mean, se = anytime[m].mean(1), anytime[m].std(1, ddof=1) / np.sqrt(n)  # s.e. over tasks, as in c
        if agent or BANDS_ALL:
            ax.fill_between(FRACS, mean - se, mean + se, color=colour, alpha=0.15 if agent else 0.10, lw=0,
                            zorder=3 if agent else 1)
        ax.plot(FRACS, mean, color=colour, lw=2.0 if agent else 1.0, ls=":" if m == "sobol" else "-",
                zorder=4 if agent else 2)
        ends.append([mean[-1], name, colour, agent])
    # Labels at the right end, nudged apart so they do not overlap.
    ends.sort(key=lambda e: e[0])
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + 0.62)
    for (_, name, colour, agent), y in zip(ends, ys):
        ax.text(1.02, y, name, color=colour, fontsize=SIZE, va="center", ha="left",
                fontweight="bold" if agent else "normal", clip_on=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 9.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "", "0.5", "", "1"])
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.grid(lw=0.3, color=GRID, zorder=0)
    ax.set_xlabel("Fraction of Budget")
    ax.set_ylabel(r"Log$_{10}$ Regret Ratio $\downarrow$")
    return {m: anytime[m].mean(1) for m in METHODS_C}


PANEL_D = "anytime"  # anytime (loss against budget) or profile (performance profile of the final losses)
TAUS = np.linspace(0, 14, 1401)  # panel d's profile: decades behind the best


def panel_d_profile(ax, loss):
    """A performance profile (Dolan & More 2002) of the final losses: for each method, the fraction
    of instances (task, seed) on which it finished within tau orders of magnitude of the best method
    on that instance. Every instance counts once, whatever its task's scale; the height at tau = 0 is
    how often a method wins, and where its curve reaches 1 is its worst instance."""
    r = {m: loss[m].ravel() for m in METHODS_C}
    n = len(next(iter(r.values())))
    rho = {m: (v[None, :] <= TAUS[:, None] + 1e-9).mean(1) for m, v in r.items()}
    area = {m: rho[m].mean() for m in METHODS_C}  # share of the plotted area under the curve
    order = sorted(METHODS_C, key=area.get, reverse=True)
    for m in reversed(order):  # agent drawn last, on top
        name, colour, _ = METHODS[m]
        agent = m == "agent"
        ax.step(TAUS, rho[m], where="post", color=colour, lw=2.0 if agent else 1.0,
                ls=":" if m == "sobol" else "-", zorder=4 if agent else 2, clip_on=False)
    handles = [plt.Line2D([], [], color=METHODS[m][1], lw=2.0 if m == "agent" else 1.0,
                          ls=":" if m == "sobol" else "-") for m in order]
    leg = ax.legend(handles, [METHODS[m][0] for m in order], loc="center left", bbox_to_anchor=(1.01, 0.5),
                    fontsize=SIZE, frameon=False, handlelength=1.4, labelspacing=0.45, borderaxespad=0)
    for text, m in zip(leg.get_texts(), order):
        text.set_color(METHODS[m][1])
        if m == "agent":
            text.set_fontweight("bold")
    ax.set_xlim(0, TAUS[-1])
    ax.set_ylim(0, 1.02)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "", "0.5", "", "1"])
    ax.grid(lw=0.3, color=GRID, zorder=0)
    ax.set_xlabel(r"Within $\tau$ Orders of Magnitude of the Best")
    ax.set_ylabel(f"Fraction of Instances ($n = {n}$) $\\uparrow$")
    return area


CBAR_ENDS = ("Worst", "Best")  # the bar carries no numbers: its two ends are named instead


FLIP = True  # draw the ramp worst-first, left to right, as its name reads


def colorbar(fig, rect, orientation, flip=False):
    """The key to the one ramp panels a and b share: the bare ramp, its ends named.

    Both panels show the same quantity -- how many orders of magnitude a value is above the
    best one -- so one bar reads for both. It carries no numbers, because only panel b's
    colours are on a fixed scale: panel a's landscapes are stretched to each task's own
    range, so there the ramp gives the ordering, not the number. Worst at the start of the
    ramp, best at its end, each named where it is: left and right when the bar lies flat,
    top and bottom when it stands up.
    """
    cax = fig.add_axes(rect)
    cb = fig.colorbar(ScalarMappable(norm=LOSS_NORM, cmap=SCALE), cax=cax,
                      orientation=orientation, ticks=[])
    cb.outline.set_visible(False)
    worst, best = CBAR_ENDS
    if orientation == "vertical":  # the scale already puts the worst at the top
        x = rect[0] + rect[2] / 2
        fig.text(x, rect[1] + rect[3] + 0.006, worst, fontsize=SIZE, va="bottom", ha="center",
                 color=INK)
        fig.text(x, rect[1] - 0.006, best, fontsize=SIZE, va="top", ha="center", color=INK)
    else:
        if flip:  # so the ramp runs the way the words read, worst on the left
            cb.ax.invert_xaxis()
        y = rect[1] + rect[3] / 2
        fig.text(rect[0] - 0.008, y, worst, fontsize=SIZE, va="center", ha="right", color=INK)
        fig.text(rect[0] + rect[2] + 0.008, y, best, fontsize=SIZE, va="center", ha="left",
                 color=INK)
    return cb


def fit_row(axes, x0, x1, box):
    """Squeeze a row of axes into [x0, x1], keeping their relative widths and gaps."""
    pos = [ax.get_position() for ax in axes]
    a, b = pos[0].x0, pos[-1].x1
    s = (x1 - x0) / (b - a)
    for ax, p in zip(axes, pos):
        ax.set_position([x0 + (p.x0 - a) * s, p.y0, p.width * s, p.height])


def draw(loss, anytime, path: Path, gap: float = 0.055, cbar: str = "right_b"):
    fig = plt.figure(figsize=(phdstyle.figsize("double", 1)[0], 7.0))
    # Row a's height is set so the square landscapes fill it; b and c/d get the rest.
    # A horizontal key needs a wider gap between the first two rows to sit in.
    outer = GridSpec(3, 1, figure=fig, height_ratios=[0.90, 2.10, 1.75],
                     hspace=0.40 if cbar in ("right_a", "below_b", "right_b") else 0.52,
                     left=0.02,
                     right=0.98, top=0.96, bottom=0.06)
    top = outer[0].subgridspec(1, len(TASKS), wspace=0.22)
    lc, rc = blocks()
    nc = lc + rc
    grid_b = outer[1].subgridspec(2, nc + 1, wspace=0.11, hspace=0.45, width_ratios=[1] * lc + [0.28] + [1] * rc)
    bottom = outer[2].subgridspec(1, 2, wspace=0.3)
    axa = panel_a(fig, top)
    narrow = cbar == "right_a"  # the vertical bar takes its room out of row a
    axb = panel_b(fig, grid_b, loss)
    axc = fig.add_subplot(bottom[0])
    axd = fig.add_subplot(bottom[1])
    mean, se = panel_c(axc, loss) if PANEL_C == "bars" else panel_c_spread(axc, loss, PANEL_C)
    if PANEL_D == "profile":
        panel_d_profile(axd, loss)
        curve = {m: anytime[m].mean(1) for m in METHODS_C}
    else:
        curve = panel_d(axd, anytime)

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    box = lambda ax: inv.transform(ax.get_tightbbox(r).get_points())
    left, right = box(axa[0])[0, 0], box(axa[-1])[1, 0]
    if narrow:
        fit_row(axa, left, right - 0.075, box)
        fig.canvas.draw()
    # One y-axis label for panel b's subplots, at a's left edge; the row makes room for it.
    b0, b3 = axb[0].get_position(), axb[nc].get_position()
    ylab = fig.text(left, (b0.y1 + b3.y0) / 2, r"Log$_{10}$ Regret Ratio $\downarrow$", rotation=90,
                    va="center", ha="left", fontsize=SIZE)
    fig.canvas.draw()
    b_left = inv.transform(ylab.get_window_extent(r).get_points())[1, 0] + 0.012
    b_left += axb[0].get_position().x0 - box(axb[0])[0, 0]  # room for the y tick labels too
    key = 0.046 if cbar == "right_b" else 0.0  # the strip row b gives up to a standing key
    for row in (axb[:nc], axb[nc:]):
        fit_row(row, b_left, right - key, box)
    fig.canvas.draw()
    # c and d share the bottom row: tight boxes from a's left edge to its right, one gap between.
    (cl, _), (cr, _) = box(axc)
    (dl, _), (dr, _) = box(axd)
    pc, pd = axc.get_position(), axd.get_position()
    pad_c, pad_d = (pc.x0 - cl, cr - pc.x1), (pd.x0 - dl, dr - pd.x1)
    room = right - left - gap - sum(pad_c) - sum(pad_d)
    wc, wd = 0.45 * room, 0.55 * room
    axc.set_position([left + pad_c[0], pc.y0, wc, pc.height])
    axd.set_position([left + pad_c[0] + wc + pad_c[1] + gap + pad_d[0], pd.y0, wd, pd.height])

    fig.canvas.draw()
    # A "Task" label centred under each block's bottom row, and the block's name over its top row.
    high = max(box(ax)[1, 1] for ax in axb[:nc])
    for name, a, b in (("Baselines", 0, lc), ("Planners", lc, nc)):
        top = axb[a:b]
        bot = [ax for ax in axb[nc + a:nc + b] if ax.axison] or top
        cx = (top[0].get_position().x0 + top[-1].get_position().x1) / 2
        fig.text(cx, min(box(ax)[0, 1] for ax in bot) - 0.010, "Task", ha="center", va="top", fontsize=SIZE)
        fig.text(cx, high + 0.004, name, ha="center", va="bottom", fontsize=LABEL, fontweight="bold")
    # A dashed rule between the baselines and the planners, as tall as the two rows.
    gx = (box(axb[lc - 1])[1, 0] + box(axb[lc])[0, 0]) / 2
    fig.add_artist(plt.Line2D([gx, gx], [box(axb[nc])[0, 1], high], transform=fig.transFigure,
                              ls=(0, (4, 3)), lw=0.7, color=REF))
    fig.canvas.draw()
    # The shared key to panels a and b, in whichever of the tried places `cbar` names. It goes
    # under row b by default: the band there is the one empty strip in the figure, and the key
    # reads after both panels it belongs to rather than between them.
    pa = axa[0].get_position()
    # Just under row a and clear of panel b's titles: the ticks hang below the bar, the name
    # beside it.
    y = min(box(ax)[0, 1] for ax in axa) - 0.028
    if cbar == "below_a":      # short, under the left of row a, reading into the gap
        colorbar(fig, [left, y, 0.19, 0.009], "horizontal", inline=True)
    elif cbar == "wide":       # the full width of row a, a rule under the landscapes
        colorbar(fig, [left, y, right - left, 0.009], "horizontal")
    elif cbar == "right_a":    # vertical, beside the landscapes
        colorbar(fig, [right - 0.050, pa.y0, 0.010, pa.height], "vertical")
    elif cbar == "corner":     # short, under the right end of row a
        w = 0.19
        colorbar(fig, [right - w, y, w, 0.009], "horizontal")
    elif cbar == "right_b":    # standing at row b's right edge, as tall as the two rows
        cx = right - 0.0173  # the wider word ends where panels a, c and d end
        y0, y1 = axb[nc].get_position().y0, axb[0].get_position().y1
        colorbar(fig, [cx - 0.0055, y0 + 0.014, 0.011, (y1 - 0.014) - (y0 + 0.014)], "vertical")
    elif cbar == "below_b":    # in the band under row b, above c and d
        # Centred on the figure, high in the band so it stays clear of the c and d letters.
        hi = min(box(ax)[0, 1] for ax in axb[nc:]) - 0.034  # under row b's own "Task" label
        w = 0.19
        colorbar(fig, [(left + right) / 2 - w / 2, hi - 0.009, w, 0.009], "horizontal",
                 flip=FLIP)

    fig.canvas.draw()
    at = box(axa[0])[1, 1]
    bt = max(box(ax)[1, 1] for ax in axb[:nc]) + 0.022  # above the block names
    ct = max(box(axc)[1, 1], box(axd)[1, 1])
    for x, y, letter in ((left, at, "a"), (left, bt, "b"), (box(axc)[0, 0], ct, "c"),
                         (box(axd)[0, 0], ct, "d")):
        fig.text(x - 0.012, y + 0.006, letter, fontsize=LETTER, fontweight="bold", va="bottom", ha="left")
    # The SVG is the copy to edit by hand: live text, named layers (phdstyle.save).
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "phdstyle"}):
        phdstyle.save(fig, path)
    plt.close(fig)
    return mean, se, curve


def main(argv=None):
    global OPTIMIZERS, METHODS_C, EXTRA, BANDS_ALL, PANEL_C, PANEL_D
    p = argparse.ArgumentParser(prog="python -m aobench.fig2", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=Path("benchmark/runs/main"), help="baseline run folder")
    p.add_argument("--agent", type=Path, default=Path("benchmark/runs/opus_xhigh"), help="agent run folder")
    p.add_argument("--seeds", type=int, default=5, help="use seeds 0..N-1 for every method")
    p.add_argument("--out", type=Path, default=Path("benchmark/figures/fig2"))
    p.add_argument("--optimizers", nargs="+", default=OPTIMIZERS, metavar="KEY",
                   help="up to six baselines for panel b (keys of figures.METHODS); Sobol is always the reference")
    p.add_argument("--extra", nargs="+", default=[], metavar="KEY=NAME=FOLDER",
                   help="more agent runs for panels c and d, e.g. sonnet_high='Sonnet, high'=benchmark/runs/sonnet_high; "
                        "they join the best-method reference that every loss is measured from")
    p.add_argument("--agent-name", default="Opus, xhigh", help="name of --agent in the figure")
    p.add_argument("--name", default="fig2", help="output file name, without extension")
    p.add_argument("--cbar", default="right_b", choices=["right_b", "below_b", "below_a", "wide", "right_a", "corner"],
                   help="where the shared colour key goes")
    p.add_argument("--bands", default="all", choices=["agent", "all"],
                   help="which curves in panel d get a standard-error band")
    p.add_argument("--panel-d", default=PANEL_D, choices=["profile", "anytime"],
                   help="panel d: performance profile of the final losses, or the loss against the budget spent")
    p.add_argument("--panel-c", default=PANEL_C, choices=["bars", "dots", "box", "violin"],
                   help="panel c: mean over tasks as bars, or the spread over tasks as dots, boxes or violins")
    a = p.parse_args(argv)
    PANEL_C = a.panel_c
    PANEL_D = a.panel_d
    BANDS_ALL = a.bands == "all"
    if not 1 <= len(a.optimizers) <= 6:
        p.error("--optimizers takes one to six keys")
    OPTIMIZERS = list(a.optimizers)
    a.out.mkdir(parents=True, exist_ok=True)
    phdstyle.use()
    data = load([a.runs, a.agent], a.seeds)
    if a.agent_name:
        METHODS["agent"] = (a.agent_name,) + METHODS["agent"][1:]
    r, g, b = to_rgb(AGENT)
    shades = [to_hex((f * r + 1 - f, f * g + 1 - f, f * b + 1 - f)) for f in (0.6, 0.4, 0.8)]  # agent tints, the first dark enough to read as text
    for i, spec in enumerate(a.extra):
        key, name, folder = spec.split("=", 2)
        METHODS[key] = (name, shades[i % len(shades)], "-")
        extra = load([Path(folder)], a.seeds)
        for t in TASKS:
            data[t][key] = extra[t]["agent"]
        EXTRA.append(key)
    METHODS_C = OPTIMIZERS + ONLY_CD + [m for m in PLANNERS if m != "agent"] + ["sobol"] + EXTRA + ["agent"]
    for t in TASKS:
        n = {m: len(data[t][m]) for m in METHODS_C}
        assert len(set(n.values())) == 1, f"{t}: uneven seeds {n}"
    loss = losses(data)
    mean, se, curve = draw(loss, anytime_losses(data), a.out / a.name, cbar=a.cbar)
    print("log10 regret ratio per task (mean over seeds) | average +/- s.e. | at 10%, 25%, 50% of budget:")
    for m in METHODS_C:
        print(f"  {METHODS[m][0]:9s}" + " ".join(f"{v:5.1f}" for v in loss[m].mean(1))
              + f" | {mean[m]:.2f} +/- {se[m]:.2f} | " + " ".join(f"{curve[m][i]:.2f}" for i in (9, 24, 49)))
    print(f"wrote {a.out}/{a.name} (.svg, .pdf and .png)")


if __name__ == "__main__":
    main()
