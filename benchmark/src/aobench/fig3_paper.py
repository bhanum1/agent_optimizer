"""Figure 3 of the paper, four panels: what the agent's decisions buy, and how its plans follow the budget.

  python -m aobench.fig3_paper --out benchmark/figures/fig3/fig3_paper

House style (phdstyle 0.4, all text one size): panel b has its own unboxed legend in the corner its
curves leave empty; panel c names its families on its right axis, and panel d drops a line from
each budget's end dot to the x axis, ticked every 0.1, and names each baseline beside its dot.

(a) Every key decision's % reduction in regret AUC against its counterfactual (aobench.decision_auc),
    one violin per planner, with its median: the LLM agents and the rule-based and learned
    selectors. The decision of panel b is ringed.
(b) One Opus xhigh decision (few_evals_10d seed 1, a 10-D sphere with 1% noise and 300
    evaluations; evaluation 120), ringed in a and here: the campaign's regret, with the decision's
    counterfactual (the optimizer before it carried on) and the best baseline; under it the
    decision's reasoning under a solid rule, condensed from decisions.md as observe, reason,
    design, each step named in a column split from its sentence by a thin rule.
(c) The share of Opus high's evaluations in each optimizer family, by the budget it was told
    (aobench.families), as 100% bars joined by ribbons.
(d) Opus high's scaled regret against the fraction of the full budget spent, one curve per budget
    it was told, the full budget with a band (+/-1 SE over seeds) and each ending in a dot; the
    baselines' full-budget finals as dots at the end of the budget (aobench.fig3d).
"""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import phdstyle  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.text import OffsetFrom  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

from . import families, fig3, fig3d  # noqa: E402
from .figures import METHODS  # noqa: E402

RUNS = Path("benchmark/runs")
MERGED = RUNS / "counterfactual_merged"
INK, REF = phdstyle.neutral["text"], phdstyle.neutral["reference"]
AGENT = METHODS["agent"][1]


def tint(colour: str, f: float) -> str:
    """`colour` mixed with white: f = 1 is the colour itself."""
    r, g, b = to_rgb(colour)
    return to_hex((f * r + 1 - f, f * g + 1 - f, f * b + 1 - f))


# Panel a: (run name in the AUC table, label, colour, table). The three LLM agents share the
# primary, lighter for the less capable settings; the selectors keep their colours from Figure 2.
PLANNERS = [("opus_xhigh", "Opus, xhigh", AGENT, RUNS / "counterfactual_xhigh/xhigh_auc.csv"),
            ("opus_high", "Opus, high", tint(AGENT, 0.65), MERGED / "opus_auc.csv"),
            ("sonnet_high", "Sonnet, high", tint(AGENT, 0.4), MERGED / "sonnet_high_auc.csv"),
            ("bandit", "Bandit", METHODS["bandit"][1], MERGED / "bandit_auc.csv"),
            ("ngopt", "NGOpt", METHODS["ngopt"][1], MERGED / "ngopt_auc.csv"),
            ("rldas", "RL-DAS", METHODS["rldas"][1], MERGED / "rldas_auc.csv")]
CAMPAIGN = "few_evals_10d/1"
XHIGH_CAMPAIGN = dict(
    decisions=[dict(after=120, branch="turbo_120", instead="TuRBO continued",
                    # condensed from the agent's rationale for block 3 (decisions.md)
                    observe="TuRBO stalled; a quadratic fits the 80 best points.",
                    reason="It is one bowl with little noise: stop exploring and solve for the minimum.",
                    design="Write a Newton method that steps to the fitted minimum.")])
STRIP = ["sobol", "lbfgsb", "cobyla", "cma_es", "gpbo", "ngopt", "bandit", "rldas"]
BUDGETS = [RUNS / f"opus_high_b{b}" for b in (10, 20, 30, 40, 50)] + [RUNS / "opus_high"]
XLIM, XTICKS = (0, 1.03), [0, 0.2, 0.4, 0.6, 0.8, 1]  # panels c and d share their x axis
MINOR = np.arange(0.1, 1, 0.2)  # minor ticks between the labelled ones: every 0.1 is marked
XLABEL = "Fraction of full budget told"
WRAP = 39  # characters a line in panel b's text: the curve's width less the step names' column
NUM = 14  # points a decision's number takes left of its steps
STEP = 46  # points from the step names to their sentences, the width of "Observe" and a gap
# Panel b: decades of empty axis above the curves, a clear corner for the legend at the house size.
HEADROOM = 4.5
# A decision's number, in a teal ring like the decision's own, beside its ring and its text.
BADGE = dict(ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=phdstyle.secondary, lw=0.8))
RING = dict(marker="o", mfc="none", mec=phdstyle.secondary, mew=1.0, ls="", zorder=6, clip_on=False)


def violins(ax, highlight):
    """Panel a: one violin per planner, its median labelled; `highlight` is [(run, task, seed, after)]."""
    clip = fig3.CLIP
    rng = np.random.default_rng(0)
    ax.axhline(0, color=REF, lw=0.6, zorder=1)
    labels = []
    for i, (run, name, colour, path) in enumerate(PLANNERS):
        rows = [r for r in fig3.read_auc(path) if r["run"] == run]
        x = np.array([r["reduction_pct"] for r in rows])
        v = ax.violinplot([np.maximum(x, clip)], positions=[i], widths=0.78, showextrema=False, bw_method=0.25)
        for b in v["bodies"]:
            b.set(facecolor=colour, edgecolor="none", alpha=0.35)
        xs = i + rng.uniform(-0.07, 0.07, len(x))
        low = x < clip
        many = len(x) > 300
        ax.scatter(xs[~low], x[~low], s=2.5 if many else 3.5, color=colour, lw=0, alpha=0.3 if many else 0.85,
                   zorder=3)
        ax.scatter(xs[low], np.full(low.sum(), clip), s=6, facecolor="white", edgecolor=colour, lw=0.5,
                   marker="v", zorder=3)
        q1, m, q3 = np.percentile(x, [25, 50, 75])
        ax.plot([i, i], [max(q1, clip), q3], color=INK, lw=2.0, zorder=4, solid_capstyle="butt")
        ax.plot([i - 0.15, i + 0.15], [m, m], color=INK, lw=1.1, zorder=5)
        ax.text(i + 0.19, m, f"{m:.0f}%".replace("-0%", "0%"), ha="left", va="center", zorder=5,
                bbox={"boxstyle": "square,pad=0.05", "fc": "white", "ec": "none"})
        for hrun, task, seed, after in highlight:
            if hrun != run:
                continue
            for r, xx in zip(rows, xs):
                if r["task"] == task and int(r["seed"]) == seed and int(r["after"]) == after:
                    ax.plot([xx], [r["reduction_pct"]], ms=6.5, **RING)
        labels.append(name.replace(", ", "\n") + f"\n(n={len(x)})")
    ax.set_xticks(range(len(PLANNERS)), labels)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(PLANNERS) - 0.35)
    ax.set_ylim(clip - 8, 104)
    ax.set_yticks([-100, -50, 0, 50, 100], [r"$\leq$$-$100%", r"$-$50%", "0", "50%", "100%"])
    ax.set_ylabel(r"Regret AUC reduction $\uparrow$")


def campaign(ax, task, agent, base, decisions):
    """Panel b's curve: the agent, its counterfactual from the decision on (in the secondary colour,
    so it stands apart from the agent it branches from), and the best baseline, in the panel's own
    legend."""
    budget = task.spec.budget
    best, b = base
    cf = phdstyle.secondary
    ax.plot(np.arange(1, len(agent) + 1), agent, color=AGENT, lw=1.7, zorder=5, solid_joinstyle="miter",
            label="Opus, xhigh")
    ax.plot(np.arange(1, len(b) + 1), b, color=METHODS[best][1], lw=1.0, zorder=2,
            label=f"{METHODS[best][0]}, best baseline")
    x = np.arange(1, budget + 1)
    for d in decisions:
        c, k = d["curve"], d["after"]
        ax.plot(x[k - 1:], c[k - 1:], color=cf, lw=1.2, ls=(0, (3.2, 1.8)), zorder=3, label=d["instead"])
        ax.plot([budget], [c[-1]], "o", ms=3, color=cf, zorder=4, clip_on=False)
    for d in decisions:
        ax.plot([d["after"]], [agent[d["after"] - 1]], ms=7, **RING)
    for i, d in enumerate(decisions, 1):  # the number that heads the same decision's text below
        ax.annotate(str(i), (d["after"], agent[d["after"] - 1]), xytext=(0, 11), textcoords="offset points",
                    **BADGE)
    lo, top = np.log10(fig3.FLOOR), np.ceil(max(agent.max(), b.max()))
    ax.set_xlim(0, budget)
    ax.set_ylim(lo - 0.5, top + HEADROOM)
    ticks = np.arange(-8, top + 1, 4)
    ax.set_yticks(ticks, [f"$10^{{{int(v)}}}$" for v in ticks])
    ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("Evaluations")
    ax.set_ylabel(r"Regret $\downarrow$")
    ax.legend(loc="upper right", handlelength=1.8, frameon=False)


def reasoning(ax, decisions):
    """Panel b's text, under its curve and a rule: each decision as one turn of the agent's
    loop, the step in the left column, its sentence in the right, the two split by one thin rule. The layout, not bold or italic, sets the
    steps apart; what the decision bought is left to the curve."""
    ax.set_axis_off()
    line = 1.5 * plt.rcParams["font.size"]  # points between sentences
    wrapped = 1.2 * plt.rcParams["font.size"]  # points between a sentence's own lines

    def at(text, x, y):
        """Write `text` `x` points right of the left edge and `y` below the top. Kept out of the layout
        so it cannot widen panel b."""
        ax.annotate(text, (0, 1), xytext=(x, -y), xycoords="axes fraction", textcoords="offset points",
                    ha="left", va="top", linespacing=1.2, in_layout=False)

    def rule(y, **kw):
        """A rule across the panel, `y` points below the top."""
        shift = ScaledTranslation(0, -y / 72, ax.figure.dpi_scale_trans)
        ax.plot([0, 1], [1, 1], transform=ax.transAxes + shift, clip_on=False, **kw)[0].set_in_layout(False)

    rule(0, color=REF, lw=0.6)
    y = top = 0.8 * line
    for i, d in enumerate(decisions, 1):
        ax.annotate(str(i), (0, 1), xytext=(NUM / 2 - 2, -y - 0.35 * line), xycoords="axes fraction",
                    textcoords="offset points", in_layout=False, **BADGE)
        for key in ("observe", "reason", "design"):
            body = textwrap.fill(d[key], WRAP)
            at(key.capitalize(), NUM, y)
            at(body, NUM + STEP, y)
            y += line + wrapped * body.count("\n")
    # One thin rule between the step names and their sentences, from the first line to the last.
    corner = OffsetFrom(ax, (0, 1), "points")
    ax.annotate("", (NUM + STEP - 5, -top + 1), xycoords=corner, xytext=(NUM + STEP - 5, -(y - line + wrapped)),
                textcoords=corner, arrowprops={"arrowstyle": "-", "color": REF, "lw": 0.6, "shrinkA": 0,
                                               "shrinkB": 0})


def flow(ax, cols):
    """Panel c: per budget told, a 100% bar of the evaluations by family, with ribbons between bars;
    the families named on the right axis, level with the last bar's bands."""
    # Palette colours, but no family takes the colour of the method it is named after in panel d
    # (CMA-ES, GP-BO), which would claim they are the same; trust-region BO shares b's TuRBO teal.
    C = phdstyle.colors
    bands = [("CMA-ES", ["CMA-ES"], C["raspberry"]),
             ("Trust-region BO", ["Trust-region BO"], C["teal"]),
             ("Global BO", ["Global BO"], C["blue"]),
             ("Quadratic, Newton", ["Quadratic model", "Finite differences", "Local search"], C["amber"]),
             ("Initial design, other", ["Initial design", "Repeats", "Other points"], REF)]
    S = np.array([v for _, v in cols]).T
    B = np.array([sum(S[families.FAMILIES.index(f)] for f in fs) for _, fs, _ in bands])
    cum = np.vstack([np.zeros(B.shape[1]), np.cumsum(B, 0)])
    pos = [float(c.replace("*", "")) for c, _ in cols]  # each bar at the budget it was told
    w = 0.05
    t = np.linspace(0, 1, 40)
    ease = (1 - np.cos(np.pi * t)) / 2
    for j, xj in enumerate(pos):
        for k, (_, _, c) in enumerate(bands):
            ax.bar(xj, B[k, j], w, bottom=cum[k, j], color=c, edgecolor="white", lw=0.5, zorder=2)
            if j < len(pos) - 1:
                x = xj + w / 2 + t * (pos[j + 1] - xj - w)
                ax.fill_between(x, cum[k, j] + ease * (cum[k, j + 1] - cum[k, j]),
                                cum[k + 1, j] + ease * (cum[k + 1, j + 1] - cum[k + 1, j]), color=c, alpha=0.28,
                                lw=0, zorder=1)
    ax.set_xlim(*XLIM)
    ax.set_ylim(0, 1)
    ax.set_xticks(XTICKS, [f"{v:g}" for v in XTICKS])
    ax.set_xticks(MINOR, minor=True)
    ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.set_ylabel("Share of evaluations")
    ax.set_xlabel(XLABEL)
    right = ax.twinx()
    right.set_ylim(0, 1)
    right.set_yticks((cum[:-1, -1] + cum[1:, -1]) / 2, [name for name, _, _ in bands])
    right.tick_params(axis="y", length=0)
    for sp in right.spines.values():
        sp.set_visible(False)


def convergence(fig, ax, curves, budgets):
    """Panel d: Opus high's scaled regret by the budget it was told, each budget named under its
    final dot; the baselines' full-budget finals as dots on the full budget's line, named beside it."""
    ramp = plt.get_cmap("phd_sequential")(np.linspace(0.35, 1.0, len(budgets)))
    for b, c in zip(budgets, ramp):
        full = b == budgets[-1]
        fig3d.agent_curve(ax, curves, b, c, band=full, lw=1.4 if full else 0.8, dot=True, alpha=0.22, ms=5)
        end = curves[("agent", b)][1].mean()
        # A drop line from its end dot to the budget on the x axis, which has a tick every 0.1.
        ax.plot([b, b], [-1, end - 0.03], color=REF, lw=0.4, zorder=1)
    ax.set_xlim(*XLIM)
    ax.set_xticks(XTICKS, [f"{v:g}" for v in XTICKS])
    ax.set_xticks(MINOR, minor=True)
    fig3d.y_axis(ax, curves)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(XLABEL)
    base = sorted((curves[(m, 1.0)][1].mean(), m) for m in STRIP if (m, 1.0) in curves)
    marks = []
    for y, m in base:
        ax.plot([1.0], [y], "o", ms=3.5, color=METHODS[m][1], mec="white", mew=0.4, ls="", zorder=4,
                clip_on=False)
        marks.append((ax.plot([1.015, 1.075], [y, y], color=REF, lw=0.4, clip_on=False)[0],
                      ax.text(1.085, y, METHODS[m][0], ha="left", va="center", clip_on=False)))

    def place():
        """Spread the baselines' names a line apart; called once the layout has fixed the axis height."""
        # Not fig3d.spread: it reads the axis height from get_position, which in a subfigure is a
        # fraction of the subfigure, not of the figure.
        lo, hi = ax.get_ylim()
        gap = 1.4 * plt.rcParams["font.size"] / 72 * fig.dpi / ax.bbox.height * (hi - lo)
        ys = [y for y, _ in base]
        for _ in range(300):
            for i in range(1, len(ys)):
                if ys[i] - ys[i - 1] < gap:
                    d = (gap - (ys[i] - ys[i - 1])) / 2
                    ys[i - 1] -= d
                    ys[i] += d
        for (y, _), (leader, text), ly in zip(base, marks, ys):
            leader.set_ydata([y, ly])
            text.set_y(ly)

    return place


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--baselines", type=Path, default=RUNS / "main")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--out", type=Path, default=Path("benchmark/figures/fig3/fig3_paper"))
    a = p.parse_args(argv)
    phdstyle.use()

    # Panel b's campaign: Opus xhigh's run, its branches, in fig3's own loader.
    fig3.CAMPAIGNS[CAMPAIGN] = XHIGH_CAMPAIGN
    task, agent, base, decisions = fig3.load(CAMPAIGN, RUNS / "opus_xhigh", a.baselines,
                                             RUNS / "counterfactual_xhigh" / "opus_xhigh")
    t, s = CAMPAIGN.split("/")
    highlight = [("opus_xhigh", t, int(s), d["after"]) for d in decisions]
    cols, _ = families.columns(BUDGETS, a.seeds, verbose=False)
    curves = fig3d.scaled(fig3d.load(RUNS / "opus_high", a.baselines, a.seeds))
    budgets = sorted(k[1] for k in curves if k[0] == "agent")
    # Panel d's dots are Figure 2's baselines and planners only (scaled with every method, as in fig3d).
    curves = {k: v for k, v in curves.items() if k[0] == "agent" or k[0] in STRIP}

    # One subfigure per row, each laid out on its own, so the labels on c's right and the width
    # b's text needs do not set the other row's columns.
    fig = plt.figure(figsize=phdstyle.figsize("double", 0.80), layout="constrained")
    rows = fig.subfigures(2, 1, height_ratios=[2.2, 1.6])
    assert isinstance(rows, np.ndarray)
    top, bottom = rows
    axd = top.subplot_mosaic("ab;ak", width_ratios=[1.1, 1], height_ratios=[1.45, 0.72])
    axd.update(bottom.subplot_mosaic("cd"))
    violins(axd["a"], highlight)
    campaign(axd["b"], task, agent, base, decisions)
    flow(axd["c"], cols)
    place = convergence(fig, axd["d"], curves, budgets)
    reasoning(axd["k"], decisions)
    # c and d share an x axis, so they are drawn the same length: the column widths are adjusted
    # until the axes, whose margins differ, come out equal.
    grid = axd["c"].get_subplotspec().get_gridspec()
    ratios = np.array([1.0, 1.0])
    for _ in range(4):
        fig.draw_without_rendering()
        wc, wd = axd["c"].get_position().width, axd["d"].get_position().width
        ratios *= [wd / wc, 1.0]
        grid.set_width_ratios(list(ratios))
    fig.draw_without_rendering()
    place()
    # Panel letters as phdstyle.figure makes them, on a, b, c and d only (k is b's text).
    size = phdstyle.palette["fonts"]["size"]
    fig._phd_letters = [(axd[k], axd[k].set_title(k, loc="left", fontsize=size, fontweight="bold"))  # type: ignore[attr-defined]
                        for k in "abcd"]
    phdstyle.save(fig, a.out)
    print(f"wrote {a.out} (.svg, .pdf and .png)")
    for run, name, _, path in PLANNERS:
        x = np.array([r["reduction_pct"] for r in fig3.read_auc(path) if r["run"] == run])
        print(f"  {name:13s} n={len(x):4d}  median {np.median(x):6.1f}%  positive {100 * (x > 0).mean():4.0f}%")
    for i, d in enumerate(decisions):
        print(f"  decision {i + 1}, eval {d['after']}: {d['instead']} ends {d['curve'][-1]:.2f}, agent {agent[-1]:.2f}")


if __name__ == "__main__":
    main()
