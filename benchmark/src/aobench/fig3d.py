"""Figure 3d: the agent told a smaller budget converges sooner, though not as far.

    python -m aobench.fig3d --agent benchmark/runs/opus_high --baselines benchmark/runs/main \
        --seeds 5 --out benchmark/figures/fig3/fig3d

x is the fraction of each task's full budget spent so far. Each agent curve is one budget the agent
was told (`<agent>_bNN` runs are NN% of the full budget, `<agent>` itself 100%) and ends where that
budget runs out. Each baseline is one dot: where it ends with the full budget.

y is scaled regret, so tasks can be averaged: per task, the log10 regret of the best point seen so
far (floored at 1e-8) is mapped linearly so that 1 is the median regret after the first evaluation
(over every campaign drawn) and 0 is the best final regret of any method or budget (the lowest
median over seeds). Each seed's curve is the mean over tasks of that seed's scaled curve; a line is
the mean of those over seeds and its band one standard error across seeds. Agent budgets use seeds
0..n-1 (`--seeds`) and are drawn only once every task has every one of them; baselines use every
seed they have. Baselines carry no band.

Four versions of the same data are written, to choose from:
  <out>_all     every budget, each with its band
  <out>_three   three budgets (smallest, middle, full) with bands, the rest as thin lines
  <out>_panels  one panel per budget, the others faint behind it
  <out>_ends    the curves without bands, beside each budget's final regret (mean, SE)
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

from .figures import METHODS, STYLE  # noqa: E402
from .tasks import SPECS  # noqa: E402

FLOOR = 1e-8
TASKS = ["few_evals_10d", "ill_conditioned", "ill_conditioned_noisy", "noise_dominated", "plateaus",
         "unstructured_2d"]
BASELINES = ["sobol", "lbfgsb", "cobyla", "bobyqa", "cma_es", "smac", "gpbo", "shiwa", "ngopt", "bandit",
             "rldas"]
GRID = np.linspace(0.02, 1, 981)  # fractions of the full budget (every task has an evaluation by 0.02)
LOG = {"on": False, "bottom": 0.05}  # log y axis (set by --logy), and where it is cut off
LIGHT, DARK = np.array(to_rgb("#BE8FD0")), np.array(to_rgb("#3B0B4A"))


def log_regret(p: Path) -> np.ndarray:
    with open(p, newline="") as f:
        return np.log10(np.maximum([float(r["regret"]) for r in csv.DictReader(f)], FLOOR))


def frac(run: Path) -> float:
    m = re.search(r"_b(\d+)$", run.name)
    return int(m.group(1)) / 100 if m else 1.0


def on_grid(c: np.ndarray, full: int, stop: float) -> np.ndarray:
    """The best-so-far curve at each grid fraction (evaluation floor(x * full)), NaN past `stop`."""
    i = np.floor(GRID * full + 1e-9).astype(int)
    v = np.where((i >= 1) & (GRID <= stop + 1e-9), c[np.clip(i, 1, len(c)) - 1], np.nan)
    return np.where(i > len(c), c[-1], v) if stop >= 1 else v


def load(agent: Path, baselines: Path, seeds: int):
    """{(name, budget): {task: [curve per seed]}} for every complete agent budget and every baseline."""
    runs = {}
    told = [r for r in agent.parent.glob(agent.name + "_b*") if r.is_dir() and re.search(r"_b\d+$", r.name)]
    for r in sorted(told, key=frac) + [agent]:
        curves = {t: [r / t / "agent" / f"seed_{s}.csv" for s in range(seeds)] for t in TASKS}
        missing = sum(not p.exists() for ps in curves.values() for p in ps)
        if missing:
            print(f"{r.name}: {missing} of {len(TASKS) * seeds} campaigns not finished, left out")
            continue
        runs[("agent", frac(r))] = {t: [log_regret(p) for p in ps] for t, ps in curves.items()}
    for b in BASELINES:
        ps = {t: sorted((baselines / t / b).glob("seed_*.csv")) for t in TASKS}
        n = min(len(v) for v in ps.values())
        if n:
            runs[(b, 1.0)] = {t: [log_regret(p) for p in v[:n]] for t, v in ps.items()}
    return runs


def scaled(runs: dict) -> dict:
    """{key: (seed curves on GRID, seed finals)}: per seed, the mean over tasks of the scaled curve."""
    hi, lo = {}, {}
    for t in TASKS:
        hi[t] = np.median([c[0] for v in runs.values() for c in v[t]])
        lo[t] = min(np.median([c[-1] for c in v[t]]) for v in runs.values())
    out = {}
    for key, v in runs.items():
        n = len(v[TASKS[0]])
        s = {t: [(c - lo[t]) / (hi[t] - lo[t]) for c in v[t]] for t in TASKS}
        curves = np.array([np.mean([on_grid(s[t][k], SPECS[t].budget, key[1]) for t in TASKS], axis=0)
                           for k in range(n)])
        finals = np.array([np.mean([s[t][k][-1] for t in TASKS]) for k in range(n)])
        out[key] = (curves, finals)
    return out


def mean_se(a: np.ndarray, axis=0):
    return a.mean(axis), a.std(axis, ddof=1) / np.sqrt(a.shape[axis])


def colour(j: int, n: int) -> np.ndarray:
    w = j / max(n - 1, 1)
    return LIGHT * (1 - w) + DARK * w


def style():
    plt.rcParams.update(STYLE)
    plt.rcParams.update({"text.color": "black", "axes.labelcolor": "black", "xtick.color": "black",
                         "ytick.color": "black"})


def x_axis(ax, label=True):
    ax.set_xlim(0, 1.0)
    ticks = np.round(np.arange(0, 1.01, 0.2), 1)
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    if label:
        ax.set_xlabel("Fraction of full budget spent")
    ax.grid(axis="y", lw=0.35, color="#EBEBEB", zorder=0)


def agent_curve(ax, curves, b, c, band=True, lw=1.4, dot=True, alpha=0.2, ms=3.5):
    seeds, finals = curves[("agent", b)]
    m, se = mean_se(seeds)
    if band:
        lower = np.maximum(m - se, LOG["bottom"] / 2) if LOG["on"] else m - se
        ax.fill_between(GRID, lower, m + se, color=c, alpha=alpha, lw=0, zorder=2)
    ax.plot(GRID, m, color=c, lw=lw, zorder=3)
    if dot:
        ax.plot(b, finals.mean(), "o", ms=ms, color=c, zorder=4, mec="white", mew=0.5, clip_on=False)


def spread(ys, ax, fig, points=7.5):
    """Label heights for values `ys` (sorted), pushed apart to at least one line of text, on ax's y scale."""
    T, inv = (np.log10, lambda v: 10 ** v) if LOG["on"] else (lambda v: v, lambda v: v)
    lo, hi = ax.get_ylim()
    gap = points / 72 / (ax.get_position().height * fig.get_figheight()) * (T(hi) - T(lo))
    lab = [float(T(y)) for y in ys]
    for _ in range(300):
        for i in range(1, len(lab)):
            if lab[i] - lab[i - 1] < gap:
                d = (gap - (lab[i] - lab[i - 1])) / 2
                lab[i - 1] -= d
                lab[i] += d
    over = lab[-1] - (T(hi) - gap)  # keep the top label below the strip's heading
    if over > 0:
        lab = [v - over for v in lab]
    return [inv(v) for v in lab]


def baseline_strip(fig, ax, curves, width=0.55, errors=False, inline=False):
    """The baselines as labelled dots in a narrow axis to the right of `ax`, sharing its y; with
    `errors`, each dot carries +/-1 SE over seeds; with `inline`, the dots sit on `ax`'s right edge
    (the end of the full budget) and only their labels are outside."""
    pos = ax.get_position()
    W = fig.get_figwidth()
    sx = fig.add_axes([pos.x1 + (0 if inline else 0.08 / W), pos.y0, width / W, pos.height], sharey=ax)
    base = sorted((curves[(b, 1.0)][1].mean(), b) for b in BASELINES if (b, 1.0) in curves)
    ys = [y for y, _ in base]
    # Labels pushed apart so they do not overlap, then drawn with a short leader to their dot.
    lo, hi = ax.get_ylim()
    lab = spread(ys, ax, fig)
    for (y, b), ly in zip(base, lab):
        if errors:
            f = curves[(b, 1.0)][1]
            sx.errorbar(0, y, f.std(ddof=1) / np.sqrt(len(f)), color=METHODS[b][1], lw=0.7, capsize=1.5,
                        zorder=2, clip_on=False)
        x0 = -0.15 if inline else 0
        sx.plot(x0, y, "o", ms=3.5, color=METHODS[b][1], mec="white", mew=0.5, zorder=3, clip_on=False)
        sx.plot([x0 + 0.08, 0.28], [y, ly], color="#BBBBBB", lw=0.4, clip_on=False)
        sx.text(0.32, ly, METHODS[b][0], va="center", ha="left", fontsize=6, clip_on=False)
    sx.set_xlim(-0.15, 1)
    sx.axis("off")
    sx.text(0.32 if inline else 0, hi + 0.01 * (hi - lo), "Baselines\n(full budget)", ha="left", va="bottom", fontsize=6)
    return sx


def y_axis(ax, curves):
    allv = [v[1].mean() for v in curves.values()] + [np.nanmin(mean_se(v[0])[0] - mean_se(v[0])[1])
                                                    for k, v in curves.items() if k[0] == "agent"]
    if LOG["on"]:
        ax.set_yscale("log")
        ax.set_ylim(LOG["bottom"], 1.05)
        ticks = [t for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0) if t >= LOG["bottom"]]
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.grid(axis="y", which="major", lw=0.35, color="#EBEBEB", zorder=0)
    else:
        ax.set_ylim(min(0, min(allv)) - 0.04, 1.02)
    ax.set_ylabel(r"Scaled regret $\downarrow$")


def budget_labels(ax, curves, budgets, cols):
    for b, c in zip(budgets, cols):
        f = curves[("agent", b)][1].mean()
        ax.text(b, f * 0.93 if LOG["on"] else f - 0.035, f"{b:g}", ha="center", va="top", fontsize=5.8, color="black", zorder=5)


def save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_all(curves, budgets, out, show=None):
    fig = plt.figure(figsize=(4.4, 2.7))
    ax = fig.add_axes([0.12, 0.15, 0.62, 0.78])
    on_ax(fig, ax, curves, budgets, show)
    save(fig, out)


def on_ax(fig, ax, curves, budgets, show=None, strip=0.55, errors=False, inline=False):
    """Every budget's curve in `ax` (bands on those in `show`), the baselines in a strip to its right."""
    show = budgets if show is None else show
    cols = [colour(j, len(budgets)) for j in range(len(budgets))]
    for b, c in zip(budgets, cols):
        if b in show:
            agent_curve(ax, curves, b, c, band=True, alpha=0.22)
        else:
            agent_curve(ax, curves, b, c, band=False, lw=0.6, dot=False)
    x_axis(ax)
    y_axis(ax, curves)
    budget_labels(ax, curves, show, [c for b, c in zip(budgets, cols) if b in show])
    ax.text(0.03, 0.97, "Agent, by the budget it was told\n(line: mean over seeds; band: ±1 SE)",
            transform=ax.transAxes, va="top", fontsize=6)
    return baseline_strip(fig, ax, curves, width=strip, errors=errors, inline=inline)


def draw_panels(curves, budgets, out):
    n = len(budgets)
    cols = [colour(j, n) for j in range(n)]
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.2, 1.65 * nrow + 0.3), sharex=True, sharey=True)
    axs = np.atleast_2d(axs)
    base = sorted((curves[(b, 1.0)][1].mean(), b) for b in BASELINES if (b, 1.0) in curves)
    for k, ax in enumerate(axs.flat):
        if k >= n:
            ax.axis("off")
            continue
        b = budgets[k]
        for bb, c in zip(budgets, cols):
            if bb != b:
                m = curves[("agent", bb)][0].mean(0)
                ax.plot(GRID, m, color="#D9D9D9", lw=0.6, zorder=1)
        for y, name in base:  # baselines as faint lines across the panel, named beside the row
            ax.axhline(y, color=METHODS[name][1], lw=0.5, alpha=0.6, zorder=1)
        agent_curve(ax, curves, b, DARK, band=True, alpha=0.25, lw=1.2)
        ax.set_title(f"Told {b:g} of the budget" if b < 1 else "Told the full budget", fontsize=7, pad=2)
        x_axis(ax, label=False)
    y_axis(axs[0, 0], curves)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"Scaled regret $\downarrow$")
    for ax in axs[-1]:
        ax.set_xlabel("Fraction of full budget spent")
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    for ax in axs[:, -1]:
        baseline_strip(fig, ax, curves)
    fig.text(0.5, -0.03, "Coloured lines: baselines at the full budget (named on the right); grey: the agent's "
             "other budgets; band: ±1 SE over seeds", ha="center", fontsize=6)
    save(fig, out)


def draw_ends(curves, budgets, out):
    fig = plt.figure(figsize=(5.4, 2.6))
    ax = fig.add_axes([0.09, 0.16, 0.5, 0.76])
    ex = fig.add_axes([0.66, 0.16, 0.2, 0.76], sharey=ax)
    cols = [colour(j, len(budgets)) for j in range(len(budgets))]
    for b, c in zip(budgets, cols):
        agent_curve(ax, curves, b, c, band=False, lw=1.3)
    x_axis(ax)
    y_axis(ax, curves)
    budget_labels(ax, curves, budgets, cols)
    ax.text(0.03, 0.97, "Agent, by the budget it was told (mean over seeds)", transform=ax.transAxes,
            va="top", fontsize=6)
    # Right: where each budget ends, mean and SE over seeds, against the baselines' full-budget means.
    base = sorted((curves[(b, 1.0)][1].mean(), b) for b in BASELINES if (b, 1.0) in curves)
    for y, name in base:
        ex.axhline(y, color=METHODS[name][1], lw=0.6, alpha=0.8, zorder=1)
    for j, (b, c) in enumerate(zip(budgets, cols)):
        m, se = mean_se(curves[("agent", b)][1])
        ex.errorbar(j, m, yerr=[[min(se, m - LOG["bottom"] / 2) if LOG["on"] else se], [se]], fmt="o", ms=3.5, color=c, mec="white", mew=0.5, ecolor=c, elinewidth=1,
                    capsize=1.5, zorder=3)
    ex.set_xticks(range(len(budgets)), [f"{b:g}" for b in budgets], fontsize=6)
    ex.set_xlim(-0.6, len(budgets) - 0.4)
    ex.set_xlabel("Budget told")
    ex.tick_params(axis="y", labelleft=False)
    ex.spines["left"].set_visible(False)
    ex.tick_params(axis="y", length=0)
    ex.set_title("Final (±1 SE)", fontsize=6.5, pad=2)
    lab = spread([y for y, _ in base], ex, fig)
    for (y, name), ly in zip(base, lab):
        ex.annotate(METHODS[name][0], (len(budgets) - 0.4, y), xytext=(len(budgets) + 0.2, ly),
                    textcoords="data", fontsize=5.8, va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color="#BBBBBB", lw=0.4))
    save(fig, out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--agent", type=Path, default=Path("benchmark/runs/opus_high"))
    p.add_argument("--baselines", type=Path, default=Path("benchmark/runs/main"))
    p.add_argument("--seeds", type=int, default=5, help="agent seeds 0..n-1, the ones every budget was run with")
    p.add_argument("--out", type=Path, default=Path("benchmark/figures/fig3/fig3d"))
    p.add_argument("--logy", action="store_true", help="log y axis; files get a _log suffix")
    a = p.parse_args(argv)
    LOG["on"] = a.logy
    if a.logy:
        a.out = a.out.with_name(a.out.name + "_log")
    curves = scaled(load(a.agent, a.baselines, a.seeds))
    for (name, b), (seeds, finals) in sorted(curves.items(), key=lambda kv: kv[1][1].mean()):
        m, se = mean_se(seeds)
        at = {x: (float(np.interp(x, GRID, m)), float(np.interp(x, GRID, se))) for x in (0.1, 0.2, 0.3, 0.5)
              if x <= b + 1e-9}
        print(f"{name:7s} {b:4g}  n={len(finals):2d}  final {finals.mean():.3f} ± {finals.std(ddof=1) / np.sqrt(len(finals)):.3f}  "
              + "  ".join(f"@{x:g}: {v:.3f}±{s:.3f}" for x, (v, s) in at.items()))
    style()
    budgets = sorted(k[1] for k in curves if k[0] == "agent")
    draw_all(curves, budgets, a.out.with_name(a.out.name + "_all"))
    draw_all(curves, budgets, a.out.with_name(a.out.name + "_three"),
             show=[budgets[0], budgets[len(budgets) // 2 - 1], budgets[-1]])
    draw_panels(curves, budgets, a.out.with_name(a.out.name + "_panels"))
    draw_ends(curves, budgets, a.out.with_name(a.out.name + "_ends"))


if __name__ == "__main__":
    main()
