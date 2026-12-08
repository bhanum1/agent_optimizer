"""Figure 3 of the paper, four panels: what the agent's decisions buy, and how its plans follow the budget.

  python -m aobench.fig3_paper --out benchmark/figures/fig3/fig3_paper

House style (phdstyle): one legend row above the panels, which names the lines of b and the
baselines' dots of d; panel c names its families on its right axis and panel d keys its budgets
with a colour bar, so neither needs labels on the curves.

(a) Every key decision's % reduction in regret AUC against its counterfactual (aobench.decision_auc),
    one violin per planner, with its median: the LLM agents and the rule-based and learned
    selectors. The decision of panel b is ringed.
(b) One Opus xhigh decision (few_evals_10d seed 1, a 10-D sphere with 1% noise and 300
    evaluations; evaluation 120), ringed in a and here: the campaign's regret, with the decision's
    counterfactual (the optimizer before it carried on) and the best baseline; under it the
    decision's reasoning, condensed from decisions.md as observe, reason, design, one sentence a
    line, and what it bought.
(c) The share of Opus high's evaluations in each optimizer family, by the budget it was told
    (aobench.families), as 100% bars joined by ribbons.
(d) Opus high's scaled regret against the fraction of the full budget spent, one curve per budget
    it was told, the full budget with a band (+/-1 SE over seeds) and each ending in a dot; the
    baselines' full-budget finals as dots at the end of the budget (aobench.fig3d).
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
from matplotlib.colors import BoundaryNorm, ListedColormap, to_hex, to_rgb  # noqa: E402
from matplotlib.text import OffsetFrom  # noqa: E402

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
RING = dict(marker="o", mfc="none", mec=INK, mew=1.0, ls="", zorder=6, clip_on=False)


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
                bbox={"boxstyle": "square,pad=0.05", "fc": "white", "ec": "none", "alpha": 0.8})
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
    """Panel b's curve: the agent, its counterfactual from the decision on, and the best baseline."""
    budget = task.spec.budget
    best, b = base
    ax.plot(np.arange(1, len(agent) + 1), agent, color=AGENT, lw=1.7, zorder=5, solid_joinstyle="miter",
            label="Opus, xhigh")
    ax.plot(np.arange(1, len(b) + 1), b, color=METHODS[best][1], lw=1.0, zorder=2)  # legend: panel d's dot
    x = np.arange(1, budget + 1)
    for d in decisions:
        c, k = d["curve"], d["after"]
        ax.plot(x[k - 1:], c[k - 1:], color=AGENT, lw=1.0, ls=(0, (3.2, 1.8)), zorder=3, label=d["instead"])
        ax.plot([budget], [c[-1]], "o", ms=3, color=AGENT, zorder=4, clip_on=False)
    for d in decisions:
        ax.plot([d["after"]], [agent[d["after"] - 1]], ms=7, **RING)
    lo, top = np.log10(fig3.FLOOR), np.ceil(max(agent.max(), b.max()))
    ax.set_xlim(0, budget)
    ax.set_ylim(lo - 0.5, top + 0.6)
    ticks = np.arange(-8, top + 1, 4)
    ax.set_yticks(ticks, [f"$10^{{{int(v)}}}$" for v in ticks])
    ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("Evaluations")
    ax.set_ylabel(r"Regret $\downarrow$")


def reasoning(ax, decisions):
    """Panel b's text, under its curve: each decision as one turn of the agent's loop, a sentence a
    line (observe roman, reason italic, design bold), and what the decision bought."""
    ax.set_axis_off()
    line = 1.5 * plt.rcParams["font.size"]  # points between lines
    at = lambda text, y, **kw: ax.annotate(text, (0, 1), xytext=(8, -y), xycoords="axes fraction",  # noqa: E731
                                           textcoords="offset points", ha="left", va="top", **kw)
    at(r"Observe $\rightarrow$ $\it{Reason}$ $\rightarrow$ $\bf{Design}$", 0)
    y = 1.6 * line
    for d in decisions:
        top = y
        for key, kw in (("observe", {}), ("reason", {"style": "italic"}), ("design", {"fontweight": "bold"})):
            at(d[key], y, **kw)
            y += line
        at(f"Eval {d['after']}: " + fig3.verdict(d["gain"]) + " than " + d["instead"], y + 2)
        y += line + 2
        # A bar down the decision's lines, in points from the axes' top-left like the text.
        corner = OffsetFrom(ax, (0, 1), "points")
        ax.annotate("", (2, -top), xycoords=corner, xytext=(2, -y), textcoords=corner,
                    arrowprops={"arrowstyle": "-", "color": tint(AGENT, 0.5), "lw": 1.4,
                                "shrinkA": 0, "shrinkB": 0})
        y += line


def flow(ax, cols):
    """Panel c: per budget told, a 100% bar of the evaluations by family, with ribbons between bars;
    the families named on the right axis, level with the last bar's bands."""
    C = phdstyle.colors
    bands = [("CMA-ES", ["CMA-ES"], METHODS["cma_es"][1]),
             ("Trust-region BO", ["Trust-region BO"], C["teal"]),
             ("Global BO", ["Global BO"], METHODS["gpbo"][1]),
             ("Quadratic, Newton", ["Quadratic model", "Finite differences", "Local search"], C["amber"]),
             ("Initial design, other", ["Initial design", "Repeats", "Other points"], METHODS["sobol"][1])]
    S = np.array([v for _, v in cols]).T
    B = np.array([sum(S[families.FAMILIES.index(f)] for f in fs) for _, fs, _ in bands])
    cum = np.vstack([np.zeros(B.shape[1]), np.cumsum(B, 0)])
    n, w = B.shape[1], 0.46
    t = np.linspace(0, 1, 40)
    ease = (1 - np.cos(np.pi * t)) / 2
    for j in range(n):
        for k, (_, _, c) in enumerate(bands):
            ax.bar(j, B[k, j], w, bottom=cum[k, j], color=c, edgecolor="white", lw=0.5, zorder=2)
            if j < n - 1:
                x = j + w / 2 + t * (1 - w)
                ax.fill_between(x, cum[k, j] + ease * (cum[k, j + 1] - cum[k, j]),
                                cum[k + 1, j] + ease * (cum[k + 1, j + 1] - cum[k + 1, j]), color=c, alpha=0.28,
                                lw=0, zorder=1)
    ax.set_xlim(-0.35, n - 1 + w / 2 + 0.02)
    ax.set_ylim(0, 1)
    ax.set_xticks(range(n), [c.replace("*", "") for c, _ in cols])
    ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.set_ylabel("Share of evaluations")
    ax.set_xlabel("Budget told (fraction of full)")
    ax.tick_params(axis="x", length=0)
    right = ax.twinx()
    right.set_ylim(0, 1)
    right.set_yticks((cum[:-1, -1] + cum[1:, -1]) / 2, [name for name, _, _ in bands])
    right.tick_params(axis="y", length=0)
    for sp in right.spines.values():
        sp.set_visible(False)


def convergence(fig, ax, curves, budgets):
    """Panel d: Opus high's scaled regret by the budget it was told, keyed by a colour bar; the
    baselines' full-budget finals as dots just past the end of the budget."""
    ramp = plt.get_cmap("phd_sequential")(np.linspace(0.35, 1.0, len(budgets)))
    for b, c in zip(budgets, ramp):
        full = b == budgets[-1]
        fig3d.agent_curve(ax, curves, b, c, band=full, lw=1.4 if full else 0.8, dot=True, alpha=0.22)
    for m in STRIP:
        if (m, 1.0) in curves:
            ax.plot([1.035], [curves[(m, 1.0)][1].mean()], "o", ms=3.5, color=METHODS[m][1], mec="white",
                    mew=0.4, ls="", zorder=4, label=METHODS[m][0])
    ax.set_xlim(0, 1.06)  # room for the baselines' dots past the budget's end; the axis line stops at 1
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    fig3d.y_axis(ax, curves)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("Fraction of full budget spent")
    # The budgets' key sits inside the panel, in the empty corner above the curves, so it takes
    # no margin from panel b, which shares d's right edge.
    edges = np.arange(len(budgets) + 1)
    key = ax.inset_axes([0.52, 0.86, 0.44, 0.045])
    cb = fig.colorbar(ScalarMappable(BoundaryNorm(edges, len(budgets)), ListedColormap(ramp)), cax=key,
                      orientation="horizontal", ticks=edges[:-1] + 0.5)
    cb.set_ticklabels([f"{b:g}" for b in budgets])
    cb.outline.set_visible(False)
    key.tick_params(length=0, pad=1.5)
    key.set_title("Budget told", pad=2, fontsize=plt.rcParams["font.size"])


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
    axd.update(bottom.subplot_mosaic("cd", width_ratios=[1, 1.15]))
    violins(axd["a"], highlight)
    campaign(axd["b"], task, agent, base, decisions)
    flow(axd["c"], cols)
    convergence(fig, axd["d"], curves, budgets)
    reasoning(axd["k"], decisions)
    phdstyle.legend(fig)
    # Panel letters as phdstyle.figure makes them, on a, b, c and d only (k is b's text).
    size = phdstyle.palette["fonts"]["letter_size"]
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
