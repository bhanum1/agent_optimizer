"""Figure 3 of the paper, four panels: what the agent's decisions buy, and how its plans follow the budget.

  python -m aobench.fig3_paper --out benchmark/figures/fig3/fig3_paper

(a) Every key decision's % reduction in regret AUC against its counterfactual (aobench.decision_auc),
    one violin per planner: the LLM agents and the rule-based and learned selectors. The decision of
    panel b is ringed.
(b) One Opus xhigh decision (few_evals_10d seed 1, evaluation 120), ringed in a and here: the task;
    the campaign's regret across the panel's width, with the decision's counterfactual (the optimizer
    before it carried on) and the best baseline; then its reasoning, condensed from decisions.md as
    observe, reason, design, one sentence a line.
(c) The share of Opus high's evaluations in each optimizer family, by the budget it was told
    (aobench.families), as 100% bars joined by ribbons.
(d) Opus high's scaled regret against the fraction of the full budget spent, one curve per budget
    it was told: the full budget with a band (+/-1 SE over seeds), the smaller ones as thin lines of
    one width, each ending in a dot; beside the baselines' full-budget finals as dots at the end of
    the budget (aobench.fig3d). No panel titles: the caption names them.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import families, fig3, fig3d  # noqa: E402
from .figures import METHODS, STYLE, WIDTH  # noqa: E402

RUNS = Path("benchmark/runs")
MERGED = RUNS / "counterfactual_merged"
# Panel a: (run name in the AUC table, label, colour, table)
PLANNERS = [("opus_xhigh", "Opus, xhigh", "#3B0B4A", RUNS / "counterfactual_xhigh/xhigh_auc.csv"),
            ("opus_high", "Opus, high", METHODS["agent"][1], MERGED / "opus_auc.csv"),
            ("sonnet_high", "Sonnet, high", "#B57CC8", MERGED / "sonnet_high_auc.csv"),
            ("bandit", "Bandit", "#6E6E6E", MERGED / "bandit_auc.csv"),
            ("ngopt", "NGOpt", METHODS["ngopt"][1], MERGED / "ngopt_auc.csv"),
            ("rldas", "RL-DAS", METHODS["rldas"][1], MERGED / "rldas_auc.csv")]
CAMPAIGN = "few_evals_10d/1"
XHIGH_CAMPAIGN = dict(
    task="10-D black box, 1% noise, 300 evaluations.",
    decisions=[dict(after=120, branch="turbo_120", instead="TuRBO continued", label_at=(298, -1.2),
                    # condensed from the agent's rationale for block 3 (decisions.md)
                    observe="TuRBO stalled; a quadratic fits the 80 best points.",
                    reason="It is one bowl with little noise: stop exploring and solve for the minimum.",
                    design="Write a Newton method that steps to the fitted minimum.")],
    agent_label=(150, -6.6), base_label=(52, 2.5))
STRIP = ["sobol", "lbfgsb", "cobyla", "cma_es", "gpbo", "ngopt", "bandit", "rldas"]
BUDGETS = [RUNS / f"opus_high_b{b}" for b in (10, 20, 30, 40, 50)] + [RUNS / "opus_high"]


def violins(ax, highlight):
    """Panel a: one violin per planner; `highlight` is [(run, task, seed, after, number, colour)]."""
    clip = fig3.CLIP
    rng = np.random.default_rng(0)
    ax.axhline(0, color="black", lw=0.6, zorder=1)
    ax.grid(axis="y", lw=0.35, color="#EBEBEB", zorder=0)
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
        ax.plot([i, i], [max(q1, clip), q3], color="black", lw=2.0, zorder=4, solid_capstyle="butt")
        ax.plot([i - 0.15, i + 0.15], [m, m], color="black", lw=1.1, zorder=5)
        ax.text(i + 0.19, m, f"{m:.0f}%".replace("-0%", "0%"), ha="left", va="center", fontsize=6, zorder=5,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
        for hrun, task, seed, after, number, c in highlight:
            if hrun != run:
                continue
            for r, xx in zip(rows, xs):
                if r["task"] == task and int(r["seed"]) == seed and int(r["after"]) == after:
                    fig3.badge(ax, xx, r["reduction_pct"], None, c, size=6.5)  # panel b's decision
        labels.append(name.replace(", ", "\n") + f"\n(n={len(x)})")
    ax.set_xticks(range(len(PLANNERS)), labels, fontsize=6.3)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(PLANNERS) - 0.35)
    ax.set_ylim(clip - 8, 104)
    ax.set_yticks([-100, -50, 0, 50, 100])
    ax.set_yticklabels([r"$\leq$$-$100%", r"$-$50%", "0", "50%", "100%"])
    ax.set_ylabel(r"Regret AUC reduction $\uparrow$")
    ax.tick_params(axis="y", length=0, pad=3)
    for s in ("left", "top", "right"):
        ax.spines[s].set_visible(False)


# Panel c's bands: families drawn together, Okabe-Ito hues as in aobench.families.
BANDS = [("CMA-ES", ["CMA-ES"], "#D55E00"),
         ("Trust-region BO", ["Trust-region BO"], "#0072B2"),
         ("Global BO", ["Global BO"], "#7FB8DA"),
         ("Quadratic, Newton", ["Quadratic model", "Finite differences", "Local search"], "#009E73"),
         ("Initial design, other", ["Initial design", "Repeats", "Other points"], "#B4B4B4")]


def flow(ax, cols):
    """Panel c: per budget told, a 100% bar of the evaluations by family, with ribbons between bars."""
    S = np.array([v for _, v in cols]).T
    B = np.array([sum(S[families.FAMILIES.index(f)] for f in fs) for _, fs, _ in BANDS])
    cum = np.vstack([np.zeros(B.shape[1]), np.cumsum(B, 0)])
    n, w = B.shape[1], 0.46
    t = np.linspace(0, 1, 40)
    ease = (1 - np.cos(np.pi * t)) / 2
    for j in range(n):
        for k, (_, _, c) in enumerate(BANDS):
            ax.bar(j, B[k, j], w, bottom=cum[k, j], color=c, edgecolor="white", lw=0.5, zorder=2)
            if B[k, j] >= 0.095:
                ax.text(j, cum[k, j] + B[k, j] / 2, f"{100 * B[k, j]:.0f}", ha="center", va="center",
                        fontsize=5.6, color="white", zorder=3)
            if j < n - 1:
                x = j + w / 2 + t * (1 - w)
                ax.fill_between(x, cum[k, j] + ease * (cum[k, j + 1] - cum[k, j]),
                                cum[k + 1, j] + ease * (cum[k + 1, j + 1] - cum[k + 1, j]), color=c, alpha=0.28,
                                lw=0, zorder=1)
    for k, (name, _, _) in enumerate(BANDS):
        ax.text(n - 1 + w / 2 + 0.12, (cum[k, -1] + cum[k + 1, -1]) / 2, name, ha="left", va="center", fontsize=6.3)
    ax.set_xlim(-0.35, n - 0.5)
    ax.set_ylim(0, 1)
    ax.set_xticks(range(n), [c.replace("*", "") for c, _ in cols])
    ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.set_ylabel("Share of evaluations")
    ax.set_xlabel("Budget told (fraction of full)", fontsize=6.5, labelpad=2)
    ax.tick_params(length=0, pad=2.5)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)


def reasoning(fig, ax, decisions):
    """Panel b's text, under its curve: each decision as one turn of the agent's loop, a sentence a
    line (observe roman, reason italic, design bold), and what the decision bought."""
    ax.set_axis_off()
    h_pt = ax.get_position().height * fig.get_figheight() * 72
    y_of = lambda pt: 1 - pt / h_pt  # noqa: E731  points from the top, to axes units
    tr = ax.transAxes
    x_text = 0.045
    fig3.run(fig, ax, 1.0, y_of(0.5), [("Observe", {}), (r"$\rightarrow$", {}), ("Reason", {"style": "italic"}),
                                        (r"$\rightarrow$", {}), ("Design", fig3.BOLD)], 6.0)
    ax.plot([0, 1], [y_of(11.5)] * 2, color=fig3.RULE, lw=0.6, transform=tr, clip_on=False)
    t = 16
    for i, d in enumerate(decisions):
        top = t
        for key, font in (("observe", {}), ("reason", {"style": "italic"}), ("design", fig3.BOLD)):
            ax.text(x_text, y_of(t), d[key], ha="left", va="top", fontsize=6.6, transform=tr, **font)
            t += 10.5
        ax.text(x_text, y_of(t + 1), f"Eval {d['after']}: " + fig3.verdict(d["gain"]) + " than "
                + d["instead"].replace("\n", " "), ha="left", va="top", fontsize=6.3, transform=tr)
        ax.plot([0.012] * 2, [y_of(top + 1), y_of(t + 8)], color=d["colour"], lw=1.1, alpha=0.45,
                transform=tr, clip_on=False, solid_capstyle="butt")
        t += 24


def convergence(fig, ax, curves, budgets):
    """Panel d: Opus high's scaled regret by the budget it was told. The full budget gets the
    band (+/-1 SE over seeds); the smaller budgets are thin lines of one width, each with a dot
    and its fraction at its end. The baselines' full-budget finals sit at the right edge."""
    cols = [fig3d.colour(j, len(budgets)) for j in range(len(budgets))]
    for b, c in zip(budgets, cols):
        full = b == budgets[-1]
        fig3d.agent_curve(ax, curves, b, c, band=full, lw=1.4 if full else 0.8, dot=True, alpha=0.22)
    fig3d.x_axis(ax)
    fig3d.y_axis(ax, curves)
    fig3d.budget_labels(ax, curves, budgets, cols)
    ax.xaxis.label.set_fontsize(6.5)
    ax.text(0.03, 0.03, "Opus high, by the budget it was told\n(band: ±1 SE over seeds, full budget)",
            transform=ax.transAxes, va="bottom", fontsize=6)
    sx = fig3d.baseline_strip(fig, ax, curves, width=0.6, inline=True)
    for txt in sx.texts:  # the dots name themselves; no heading over them
        if txt.get_text().startswith("Baselines"):
            txt.remove()
    return sx


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--baselines", type=Path, default=RUNS / "main")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--out", type=Path, default=Path("benchmark/figures/fig3/fig3_paper"))
    a = p.parse_args(argv)
    fig3d.style()

    # Panel b's campaign: Opus xhigh's run, its branches, in fig3's own loader.
    fig3.CAMPAIGNS[CAMPAIGN] = XHIGH_CAMPAIGN
    task, agent, base, decisions = fig3.load(CAMPAIGN, RUNS / "opus_xhigh", a.baselines,
                                             RUNS / "counterfactual_xhigh" / "opus_xhigh")
    t, s = CAMPAIGN.split("/")
    highlight = [("opus_xhigh", t, int(s), d["after"], i + 1, d["colour"]) for i, d in enumerate(decisions)]
    cols, _ = families.columns(BUDGETS, a.seeds, verbose=False)
    curves = fig3d.scaled(fig3d.load(RUNS / "opus_high", a.baselines, a.seeds))
    budgets = sorted(k[1] for k in curves if k[0] == "agent")
    # Panel d's strip shows Figure 2's baselines and planners only (scaled with every method, as in fig3d).
    curves = {k: v for k, v in curves.items() if k[0] == "agent" or k[0] in STRIP}

    W, H = WIDTH, 5.54
    fig = plt.figure(figsize=(W, H))
    fy = lambda inch: inch / H  # noqa: E731  heights are set in inches from the bottom of the page
    # Row 1: a beside b, which is its curve across the panel's width over the decision's reasoning.
    axa = fig.add_axes([0.075, fy(2.95), 0.405, fy(2.51)])
    axb = fig.add_axes([0.60, fy(3.71), 0.385, fy(1.53)])  # under the task's line
    axk = fig.add_axes([0.535, fy(2.43), 0.455, fy(0.86)])
    # Row 2: c and d; both rows split at the middle of the page.
    axc = fig.add_axes([0.075, fy(0.45), 0.30, fy(1.65)])
    axd = fig.add_axes([0.6, fy(0.45), 0.29, fy(1.65)])
    violins(axa, highlight)
    fig.text(0.57, fy(5.39), XHIGH_CAMPAIGN["task"], ha="left", va="top", fontsize=6.8)
    fig3.panel_b(axb, CAMPAIGN, task, agent, base, decisions, numbered=False)
    reasoning(fig, axk, decisions)
    flow(axc, cols)
    convergence(fig, axd, curves, budgets)

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    tb = lambda ax: inv.transform(ax.get_tightbbox(r).get_points())  # noqa: E731
    top1 = max(tb(axa)[1, 1], tb(axb)[1, 1])
    top2 = max(tb(axc)[1, 1], tb(axd)[1, 1])
    for letter, x, top in (("a", tb(axa)[0, 0], top1), ("b", tb(axk)[0, 0], top1),
                           ("c", tb(axc)[0, 0], top2), ("d", tb(axd)[0, 0], top2)):
        # In the corner beside the panel's top, not in a row of its own above it.
        fig.text(x - 0.005, top, letter, fontsize=11, va="top", ha="right", **fig3.BOLD)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(a.out.with_suffix(f".{ext}"), dpi=300)
    print(f"wrote {a.out} (.pdf and .png)")
    for run, name, _, path in PLANNERS:
        x = np.array([r["reduction_pct"] for r in fig3.read_auc(path) if r["run"] == run])
        print(f"  {name:13s} n={len(x):4d}  median {np.median(x):6.1f}%  positive {100 * (x > 0).mean():4.0f}%")
    for i, d in enumerate(decisions):
        print(f"  decision {i + 1}, eval {d['after']}: {d['instead']} ends {d['curve'][-1]:.2f}, agent {agent[-1]:.2f}")


if __name__ == "__main__":
    main()
