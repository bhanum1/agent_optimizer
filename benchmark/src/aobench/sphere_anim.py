"""Figure 3's campaign as an animation in the form of Figure 4b's: the agent beside COBYLA.

    .venv/bin/python -m aobench.sphere_anim --out benchmark/figures/fig3/fig3b.gif

The task is Figure 3's: a 10-dimensional black box with 1% noise (BBOB f1, the sphere, though
the agent is not told so) and 300 evaluations. Two maps of the same landscape, one per method:
regret on the plane through the optimum spanned by two of the ten variables, as Figure 2a draws
it. A projection to two variables is a view, not the whole space. As in `aobench.fig4_anim`,
each map carries one dot, the moving average of the method's picks in these coordinates, with
the ellipse of their moving spread and the path the dot leaves; on the right, how good each pick
is (its noise-free regret) with the same moving average.

The baseline is COBYLA, the task's designated good solver. Figure 3's best baseline here is
the bandit, which spends 175 of its 300 evaluations running COBYLA and ends within a factor of
1.4 of it, but part of the bandit's run (its GP-BO arm) does not replay exactly, and the picks
must be replayed: a baseline's saved trace has only y and regret. COBYLA is replayed from its
seed and checked against the saved y, evaluation by evaluation.

The agent's last 42 evaluations are a deliberate spread over the box, to check for a basin
the first 258 missed (the score is the best single measurement, so the check costs nothing).
They are not a search, so they do not move the dot: the walk stops at evaluation 258.
"""
from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator, ScalarFormatter  # noqa: E402

from .fig2 import SCALE  # noqa: E402
from .fig3 import load, workspace  # noqa: E402
from .fig3_anim import points  # noqa: E402
from .fig4_anim import COLOURS, GREY, INK, Walker, captions, ema, layout, save, smoothstep  # noqa: E402
from .figures import METHODS  # noqa: E402

CAMPAIGN = "few_evals_10d/1"
BASELINE = "cobyla"
DIMS = (0, 1)
FLOOR = 1e-10  # a pick's regret is drawn no lower than this
# The maps' colour scale is fixed, log10 regret from VMIN to VMAX. On a sphere each tenfold zoom
# moves the regrets in view down two decades, so a fixed log scale keeps colour in the picture
# at every zoom. The views are a fixed ladder of half-widths about the optimum, a decade apart
# (LEVELS; the first is the whole box). Each map steps down the ladder, never back up, once its
# dot and ellipse fit the next rung with room to spare, taking STEP frames per rung.
VMIN, VMAX = -11, 2
LEVELS = 10.0 ** np.arange(1, -5, -1)
W_MAX, STEP, ROOM = LEVELS[0], 10, 1.6
RESTART = 3.0  # a baseline pick this many decades worse than its best so far is a restart
EXPLORE = "explore_maximin"  # the closing check for a missed basin
# The moments the walk stops at, condensed from the campaign's decisions.md (the note after
# 47 and blocks 5 and 8).
MOMENTS = {
    47: ("Evaluation 47  ·  Decision 1", [
        ("Observe", "A quadratic fits all 47 points"),
        ("Reason", "Its minimum can be computed"),
        ("Design", "Jump to the fitted minimum")]),
    126: ("Evaluation 126  ·  Decision 2", [
        ("Observe", "The trust region has stalled"),
        ("Reason", "Noise is tiny, so slopes can be measured"),
        ("Design", "Write its own Newton method")]),
    258: ("Evaluation 258", [
        ("Observe", "Repeats at the best read identical"),
        ("Reason", "Only a missed basin could do better"),
        ("Design", "Check far corners with the last 42")]),
}


def replay(task_key: str, solver: str, seed: int, saved: Path) -> np.ndarray:
    """The solver's picks, replayed as `aobench.run` ran it, checked against the saved y."""
    from .baselines import OptimizerExhausted, make_solver
    from .tasks import make_task
    warnings.filterwarnings("ignore")
    task = make_task(task_key, seed=seed)
    opt = make_solver(solver, task.bounds, seed, task.spec.budget, noisy=task.spec.beta > 0)
    with open(saved) as f:
        want = np.array([float(r["y"]) for r in csv.DictReader(f)])
    X, Y = [], []
    for _ in range(len(want)):
        try:
            x = opt.ask(1)
        except OptimizerExhausted:
            break
        ev = task.evaluate(x[0])
        opt.tell(x, [ev.y])
        X.append(x[0])
        Y.append(ev.y)
    if len(Y) != len(want) or not np.allclose(Y, want):
        raise SystemExit(f"{solver} does not replay {task_key} seed {seed}; its picks would be fiction")
    return np.array(X)


def build(a):
    task, _agent, _base, decisions = load(CAMPAIGN, a.runs, a.baselines, a.branches)
    key, seed = CAMPAIGN.split("/")
    seed = int(seed)
    X, labels = points(workspace(a.runs, key, seed) / ".agentoptimizer" / "data.csv", task)
    G = replay(key, BASELINE, seed, a.baselines / key / BASELINE / f"seed_{seed}.csv")
    n = len(X)
    d0, d1 = DIMS
    xo = np.asarray(task._problem.optimum.x, dtype=float)
    regret = lambda P: np.log10(np.maximum([task._problem(x) - task.f_opt for x in P], FLOOR))  # noqa: E731
    ra, rg = regret(X), regret(G)

    explore = np.array([lab == EXPLORE for lab in labels])
    stop = int(np.argmax(explore)) if explore.any() else n  # evaluations before the check
    if explore[stop:].sum() != n - stop:
        raise SystemExit("the closing check is not the campaign's last block")
    cuts = [d["after"] for d in decisions]
    at = sorted({*cuts, stop})
    if at != sorted(MOMENTS):
        raise SystemExit(f"the captions are for evaluations {sorted(MOMENTS)}, the campaign's are {at}")

    # ---- the storyboard: e evaluations shown, and the moment on screen if any ----------
    frames = []
    HOLD = 30
    e = 0
    while e < n:
        e = min(e + (1 if e < 140 else 3), n)
        skipped = [m for m in at if e > m and not any(f["m"] == m for f in frames)]
        e = min([e, *skipped])  # never step over a moment
        frames.append({"e": e, "m": None})
        if e in at:
            frames += [{"e": e, "m": e}] * HOLD
    frames += [{"e": n, "m": None, "end": True}] * 30

    # ---- the figure ----------------------------------------------------------------------
    fig, (axp, axg, cax, axr), _info_cap, _info = layout(
        height=5.25, titles=("Agent", "COBYLA (best baseline)"))
    caption = captions(fig)
    p = axr.get_position()  # room for the colour bar's label beside the regret axis
    axr.set_position([p.x0 + 0.025, p.y0, p.width - 0.025, p.height])
    # Coordinates are offsets from the optimum, so a view is a half-width w about the star:
    # each axis spans [max(box low, -w), min(box high, w)], the whole box at w = 10.
    box = np.array([[-5 - xo[d0], 5 - xo[d0]], [-5 - xo[d1], 5 - xo[d1]]])

    def lims(w):
        return np.c_[np.maximum(box[:, 0], -w), np.minimum(box[:, 1], w)]

    def plane(L, n=121):
        """log10 regret on the plane through the optimum, over the view L."""
        u, v = np.linspace(*L[0], n), np.linspace(*L[1], n)
        z = np.empty((n, n))
        x = xo.copy()
        for i, b in enumerate(v):
            for j, a_ in enumerate(u):
                x[d0], x[d1] = xo[d0] + a_, xo[d1] + b
                z[i, j] = task._problem(x) - task.f_opt
        return np.log10(np.maximum(z, 10.0 ** VMIN))

    ims = {}
    for ax in (axp, axg):
        L = lims(W_MAX)
        ims[ax] = ax.imshow(plane(L), origin="lower", extent=L.ravel(), cmap=SCALE, vmin=VMIN,
                            vmax=VMAX, interpolation="bilinear", aspect="auto", zorder=0)
        ax.plot(0, 0, marker="*", ms=15, mfc="white", mec="black", mew=0.6, zorder=8)
        ax.set_xlabel(f"$x_{d0} - x_{d0}^*$")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(4))
            fmt = ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((-1, 2))
            axis.set_major_formatter(fmt)
        ax.xaxis.get_offset_text().set_fontsize(6.5)
        ax.yaxis.get_offset_text().set_fontsize(6.5)
    axp.set_ylabel(f"$x_{d1} - x_{d1}^*$")
    cb = fig.colorbar(ims[axp], cax=cax)
    ticks = list(range(VMIN + 1, VMAX + 1, 2))
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"$10^{{{t}}}$" for t in ticks])
    cb.set_label("Regret on this plane", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    phase = lambda i: sum(i >= c for c in cuts)  # noqa: E731  evaluation i (0-based) -> colour
    colours = [COLOURS[phase(i)] for i in range(n)]
    walked = np.flatnonzero(~explore)  # the picks that move the dot
    Q, QG = X[:, [d0, d1]] - xo[[d0, d1]], G[:, [d0, d1]] - xo[[d0, d1]]
    walk = Walker(axp, Q, walked, [colours[i] for i in walked])
    # COBYLA stalls near the optimum and restarts from a random point; it is shown up to
    # there, frozen at its last pick before the restart, with its moving average held level.
    best_g = np.minimum.accumulate(rg)
    jump = np.flatnonzero(rg[1:] > best_g[:-1] + RESTART)
    g_end = int(jump[0]) + 1 if len(jump) else len(G)  # COBYLA's picks shown
    gwalk = Walker(axg, QG, np.arange(g_end), [GREY] * g_end)

    # how good each pick is: its regret, with the moving average of the log
    agent_c, base_c = METHODS["agent"][1], "#7E8A96"
    ma = ema(ra[walked][:, None], np.arange(len(walked)))[:, 0]
    mg = ema(rg[:, None], np.arange(len(G)))[:, 0]
    axr.set_xlim(0, n + 1)
    axr.set_ylim(np.log10(FLOOR) - 0.3, 3.0)
    axr.set_yticks(range(-10, 3, 2))
    axr.set_yticklabels([f"$10^{{{t}}}$" for t in range(-10, 3, 2)])
    axr.tick_params(axis="y", length=0)
    axr.set_xlabel("Evaluations")
    axr.set_ylabel(r"Regret of the pick $\downarrow$")
    axr.set_title("How good each pick is", fontsize=9, loc="left", fontweight="bold", pad=16)
    axr.grid(axis="y", lw=0.35, color="#EBEBEB")
    for sp in ("top", "right", "left"):
        axr.spines[sp].set_visible(False)
    gdots = axr.scatter([], [], s=9, c="#C9CED3", edgecolors="none", zorder=2)
    adots = axr.scatter([], [], s=15, linewidths=0.4, zorder=3)
    gmed, = axr.plot([], [], color=base_c, lw=1.6, zorder=4)
    amed, = axr.plot([], [], color=agent_c, lw=2.2, zorder=5)
    axr.legend([Line2D([], [], color=agent_c, lw=2.2), Line2D([], [], color=base_c, lw=1.6)],
               ["Agent", "COBYLA"], loc="lower left", fontsize=6.8, frameon=False)
    vls = [axr.axvline(c, color="#9A9A9A", lw=0.7, ls=":", zorder=1, visible=False) for c in at]
    colour_at = {cuts[0]: COLOURS[1], cuts[1]: COLOURS[2], stop: INK}

    def reach(w, j):
        """How far a walker's dot and ellipse reach from the star after its j-th pick."""
        if j == 0:
            return W_MAX
        m, C = w.E[j - 1], w.C[j - 1]
        return np.linalg.norm(m) + 2 * np.sqrt(max(np.linalg.eigvalsh(C)[-1], 0))

    def rung(r):
        """The deepest rung of the ladder that holds reach r with room to spare."""
        return int(np.sum(LEVELS >= ROOM * r)) - 1

    zoom = {axp: [], axg: []}
    for ax, w, count in ((axp, walk, lambda e: int((walked < e).sum())),
                         (axg, gwalk, lambda e: min(e, g_end))):
        target, pos = 0, 0.0
        for f in frames:
            target = max(target, rung(reach(w, count(f["e"]))))
            pos = min(target, pos + 1 / STEP)
            i = int(pos)
            t = pos - i  # eased between rung i and i + 1, in log
            lw = np.log10(LEVELS[i]) if t == 0 else (
                (1 - smoothstep(t)) * np.log10(LEVELS[i]) + smoothstep(t) * np.log10(LEVELS[i + 1]))
            zoom[ax].append(10 ** lw)

    def draw(fi):
        f = frames[fi]
        e = f["e"]
        k = int((walked < e).sum())  # picks so far that move the dot
        walk.at(k)
        gwalk.at(min(e, g_end))
        for ax in (axp, axg):
            L = lims(zoom[ax][fi])
            ims[ax].set_data(plane(L))
            ims[ax].set_extent(L.ravel())
            ax.set_xlim(*L[0])
            ax.set_ylim(*L[1])
        ev = np.arange(1, e + 1)
        adots.set_offsets(np.c_[ev, ra[:e]])
        adots.set_facecolor(["none" if explore[i] else colours[i] for i in range(e)] or "none")
        adots.set_edgecolor(["#8A8A8A" if explore[i] else "black" for i in range(e)] or "none")
        gdots.set_offsets(np.c_[ev, rg[:e]][:g_end])
        tail = [e] if e > stop else []  # held level through the closing check, like COBYLA's
        amed.set_data(np.r_[walked[:k] + 1, tail], np.r_[ma[:k], ma[k - 1:k] if tail else []])
        gmed.set_data(ev, np.r_[mg[:min(e, g_end)], np.full(max(e - g_end, 0), mg[g_end - 1])])
        for c, ln in zip(at, vls):
            ln.set_visible(e >= c)

        if f.get("end"):
            caption("")
        elif f["m"] is not None:
            caption(*MOMENTS[f["m"]], colour_at[f["m"]])
        elif e < at[0]:
            caption(f"Minimize a noisy {task.dim}-D black box", [
                ("", f"The maps show 2 of its {task.dim} variables.")])
        else:
            m = max(c for c in at if c <= e)
            caption(MOMENTS[m][0], MOMENTS[m][1][2:], colour_at[m])
        return ()

    out = {ax: np.mean([np.abs(w.E[max(c(f["e"]), 1) - 1]).max() > zoom[ax][i]
                        for i, f in enumerate(frames)])
           for ax, w, c in ((axp, walk, lambda e: int((walked < e).sum())),
                            (axg, gwalk, lambda e: min(e, g_end)))}
    summary = dict(frames=len(frames), moments=at, cobyla_shown=g_end,
                   dot_out_of_view=(round(out[axp], 3), round(out[axg], 3)),
                   rungs=(round(min(zoom[axp]), 6), round(min(zoom[axg]), 6)),
                   final_pick_regret=(round(float(ra[stop - 1]), 1), round(float(rg[g_end - 1]), 1)))
    return fig, draw, frames, summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", type=Path, default=Path("benchmark/runs/opus_high"))
    p.add_argument("--baselines", type=Path, default=Path("benchmark/runs/main"))
    p.add_argument("--branches", type=Path, default=Path("benchmark/runs/counterfactual"))
    p.add_argument("--out", type=Path, default=Path("benchmark/figures/fig3/fig3b.gif"))
    a = p.parse_args(argv)
    fig, draw, frames, summary = build(a)
    save(fig, draw, frames, a.out)
    print(a.out, summary)


if __name__ == "__main__":
    main()
