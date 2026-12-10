"""Figure 5 of the paper: Cheapest Lunch against an LLM that picks every batch itself, on the
batched MOF campaign (MAT-5, batches of four, 100 evaluations; data in benchmark/batch/).

  python -m aobench.fig5_paper --out benchmark/figures/fig5/fig5_paper

House style (phdstyle). Cheapest Lunch is the primary (violet) and the LLM optimizer amber, the
comparator's colour in Figure 4; black box is a solid line and grey box a dashed one.

(a) Acceleration factor over random search to a top-1% MOF (uptake at or above the pool's 99th
    percentile), per mode: random search's mean evaluations over the method's, five seeds per
    bar against 100 random-search runs (seeds 0..99, simulated on the pool as the benchmark's
    pool_random draws them; seeds 0-2 are the three archived runs), error bars the propagated
    standard errors.
(b) Regret (the pool's best uptake minus the best found) against cumulative model cost, mean over
    five seeds with a band of one standard error.
(c) What each method picks, grey box, five seeds, side by side under the method's name and
    its approach, how it chooses, with the best uptake found so far (mean over seeds) on a second axis. Each pick is, in this order:
    exploitative, if it is among the 10% of unsampled MOFs nearest (Euclidean, 26 min-max-scaled
    descriptors) the best MOF found before its batch; shared, if at least two other seeds of the
    same method also picked it, at any time; exploratory otherwise. Shares per batch over the five seeds, smoothed over three batches.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import phdstyle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

from aobench.pool_task import DATA as POOL_DATA  # noqa: E402

DATA = Path("benchmark/batch")
POOL = Path("benchmark/graybox/pool/mat_5.csv")  # the same 8540 MOFs, row for row
BATCH, BUDGET = 4, 100
METHODS = {"CheapestLunch": ("Cheapest Lunch", phdstyle.primary),
           "LLM optimizer": ("LLM optimizer", phdstyle.colors["amber"])}
MODES = {"Black box": ("Black box", "-"), "Gray box": ("Grey box", "--")}
INK, REF, GRID = phdstyle.neutral["text"], phdstyle.neutral["reference"], phdstyle.neutral["grid"]
F = phdstyle.palette["fonts"]
SIZE = F["size"]  # one size for all text; only the panel letters are bold
W, H = phdstyle.figsize("double", 1)[0], 4.6
# Panel c's 26 descriptors (the exploration export's x1..x26) as columns of the full MAT-5 table.
DESCRIPTORS = ["x6", "x14", "x61", "x69", "x77", "x85", "x89", "x96", "x98", "x137", "x143", "x165", "x184",
               "x206", "x208", "x231", "x260", "x280", "x281", "x284", "x294", "x334", "x367", "x374", "x378",
               "x80"]
# The palette's next three hues in its order after the two method colours (violet, amber).
KINDS = {"Shared": phdstyle.colors["raspberry"], "Exploitative": phdstyle.colors["blue"],
         "Exploratory": phdstyle.colors["teal"]}  # stacked bottom to top
HOW = {"CheapestLunch": "LLM designs optimizers", "LLM optimizer": "LLM selects every batch"}


def _rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def random_search(pool: Path, seeds: int) -> np.ndarray:
    """Evaluations random search needs to a top-1% MOF, one per seed, counted as for the runs:
    to the end of the first batch of four that holds one, or the whole budget if none does."""
    y = np.array([float(r["y"]) for r in _rows(pool)])
    target = np.percentile(y, 99)
    out = []
    for s in range(seeds):
        # aobench.baselines.pool_random's draw: a seeded permutation of the pool, taken in order.
        hits = np.flatnonzero(y[np.random.default_rng(s).permutation(len(y))[:BUDGET]] >= target)
        out.append(min(BUDGET, (hits[0] // BATCH + 1) * BATCH) if len(hits) else BUDGET)
    return np.array(out, dtype=float)


def acceleration(folder: Path, rnd: np.ndarray):
    """(method, mode) -> (factor, error) from the runs' evaluations to a top-1% MOF."""
    used = defaultdict(list)
    for r in _rows(folder / "run_results.csv"):
        used[r["model"], r["mode"]].append(float(r["evaluations_used_for_plot"]))
    archived = np.array(used.pop(("Random search", "Shared baseline")))
    assert np.array_equal(archived, rnd[:len(archived)]), "the simulation no longer matches the archived runs"
    rm, rse = rnd.mean(), rnd.std(ddof=1) / np.sqrt(len(rnd))
    out = {}
    for key, v in used.items():
        v = np.array(v)
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        acc = rm / m
        out[key] = (acc, acc * np.hypot(rse / rm, se / m))
    return out


def bars(ax, acc):
    w = 0.34
    for i, (meth, (_, col)) in enumerate(METHODS.items()):
        for j, mode in enumerate(MODES):
            v, e = acc[meth, mode]
            x = j + (i - 0.5) * w
            # Bars grow from 1x, the zero of a ratio, so one below the line points down.
            ax.bar(x, v - 1, bottom=1, width=w * 0.9, color=col, lw=0, zorder=2)
            ax.errorbar(x, v, yerr=[[min(e, v * 0.4)], [e]], fmt="none", ecolor=INK, elinewidth=0.7,
                        capsize=1.6, capthick=0.7, zorder=3)
    ax.set_yscale("log")
    ax.axhline(1.0, color=REF, lw=0.8, zorder=1)
    ax.set_ylim(0.6, 9)  # headroom above 5x: a clear corner for the legend
    ax.set_yticks([1, 2, 5], ["1×", "2×", "5×"])
    ax.minorticks_off()
    ax.set_ylabel("Acceleration factor\nto top-1% candidate")
    ax.set_xticks(range(len(MODES)), [name for name, _ in MODES.values()])
    ax.set_xlim(-0.6, len(MODES) - 0.4)
    ax.tick_params(axis="x", length=0, pad=4)


def cost(ax, folder: Path):
    curves = defaultdict(list)
    for r in _rows(folder / "plot_curves.csv"):
        curves[r["model"], r["mode"]].append([float(r[k]) for k in ("cumulative_model_cost_usd",
                                              "mean_best_regret_mol_per_kg", "lower_band_mol_per_kg",
                                              "upper_band_mol_per_kg")])
    for (meth, mode), pts in curves.items():
        x, y, lo, hi = np.array(pts).T
        col, ls = METHODS[meth][1], MODES[mode][1]
        ax.fill_between(x, lo, hi, step="post", color=col, alpha=0.15, lw=0, zorder=1)
        ax.step(x, y, where="post", color=col, ls=ls, lw=1.4, zorder=2)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.set_xticks(range(0, 13, 4), [f"${v}" for v in range(0, 13, 4)])
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xlabel("Cumulative model cost (USD)")
    ax.set_ylabel("Regret (mol/kg)")


def picks(evaluations: Path, pool: Path) -> dict[str, np.ndarray]:
    """Grey box: method -> (seed, batch) array of each pick's kind, an index into KINDS."""
    with open(pool, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[c]) for c in DESCRIPTORS] for r in rows])
    X = (X - X.min(0)) / (X.max(0) - X.min(0))
    y = np.array([float(r["y"]) for r in rows])
    runs = defaultdict(dict)
    for r in _rows(evaluations):
        if r["mode"] == "Gray box":
            runs[r["model"]].setdefault(int(r["seed"]), []).append((int(r["evaluation"]), int(r["candidate_pool_index"])))
    out = {}
    for meth, seeds in runs.items():
        ids = {s: np.array([i for _, i in sorted(v)]) for s, v in seeds.items()}
        kinds = []
        for s, mine in ids.items():
            others = defaultdict(int)
            for t, theirs in ids.items():
                for i in set(theirs) if t != s else ():
                    others[i] += 1
            batch, k = np.arange(len(mine)) // BATCH, []
            for n, i in enumerate(mine):
                seen = mine[batch < batch[n]]
                kind = 2
                if len(seen):
                    d = cdist(X[[seen[np.argmax(y[seen])]]], X)[0]
                    free = np.ones(len(y), bool)
                    free[seen] = False
                    if (d[free] < d[i]).sum() + 1 <= 0.1 * free.sum():  # its rank by distance, 1 = nearest
                        kind = 1
                if kind == 2 and others[i] >= 2:
                    kind = 0
                k.append(kind)
            kinds.append(np.array(k).reshape(-1, BATCH))
        out[meth] = np.stack(kinds)
    return out


def best_so_far(evaluations: Path) -> dict[str, np.ndarray]:
    """Grey box: method -> (seed, evaluation) array of the best uptake found up to each evaluation."""
    runs = defaultdict(lambda: defaultdict(list))
    for r in _rows(evaluations):
        if r["mode"] == "Gray box":
            runs[r["model"]][r["seed"]].append((int(r["evaluation"]), float(r["co2_uptake_mol_per_kg"])))
    return {m: np.array([np.maximum.accumulate([u for _, u in sorted(v)]) for v in seeds.values()])
            for m, seeds in runs.items()}


def strategy(ax, kinds: np.ndarray, best: np.ndarray, meth: str) -> plt.Axes:
    """One method's share of each kind of pick over the run, under how it chooses, and on a second
    axis the best uptake found so far (mean over seeds)."""
    share = np.stack([(kinds == k).mean((0, 2)) for k in range(len(KINDS))]) * 100
    share = np.stack([np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, "valid") for v in share])
    # Each batch's share at its middle, held flat to the run's two ends.
    x = np.r_[0, np.arange(share.shape[1]) * BATCH + BATCH / 2, BUDGET]
    ax.stackplot(x, np.pad(share, ((0, 0), (1, 1)), mode="edge"), colors=list(KINDS.values()), lw=0)
    ax.set_xlim(0, BUDGET)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 101, 25))
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Evaluations")
    up = ax.twinx()
    up.step(np.arange(1, best.shape[1] + 1), best.mean(0), where="post", color=INK, lw=1.2)
    up.set_ylim(0, 10)
    up.set_yticks([0, 5, 10])
    up.spines["right"].set_visible(True)
    # The method's name in a heavier box of its colour, how it picks in a lighter one below.
    name, col = METHODS[meth]
    for y0, lw in ((1.33, 1.6), (1.08, 0.8)):
        ax.add_artist(FancyBboxPatch((0, y0), 1, 0.2, boxstyle="round,pad=0,rounding_size=0.02", fc="white",
                                     ec=col, lw=lw, transform=ax.transAxes, clip_on=False))
    ax.text(0.5, 1.43, name, ha="center", va="center", transform=ax.transAxes)
    ax.text(0.5, 1.18, HOW[meth], ha="center", va="center", transform=ax.transAxes)
    return up


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--pool", type=Path, default=POOL)
    p.add_argument("--descriptors", type=Path, default=POOL_DATA / "mat_5" / "main.csv",
                   help="the full MAT-5 table (8540 rows, descriptors x1..x396), row for row as --pool")
    p.add_argument("--random-seeds", type=int, default=100)
    p.add_argument("--out", type=Path, default=Path("benchmark/figures/fig5/fig5_paper"))
    a = p.parse_args(argv)
    phdstyle.use()
    fig = plt.figure(figsize=(W, H))

    def inches(x, y, w, h):
        return fig.add_axes((x / W, y / H, w / W, h / H))

    axa = inches(0.55, 2.75, 1.75, 1.45)
    axb = inches(3.0, 2.75, W - 3.05, 1.45)
    axc = [inches(0.8, 0.4, 2.3, 1.1), inches(3.55, 0.4, 2.3, 1.1)]

    rnd = random_search(a.pool, a.random_seeds)
    acc = acceleration(a.data / "acceleration", rnd)
    bars(axa, acc)
    cost(axb, a.data / "cost")
    kinds = picks(a.data / "acceleration" / "evaluations.csv", a.descriptors)
    best = best_so_far(a.data / "acceleration" / "evaluations.csv")
    up = [strategy(ax, kinds[meth], best[meth], meth) for ax, meth in zip(axc, METHODS)]
    # Both panels share both axes: picks named on the left of the first, uptake on the right of the second.
    axc[0].set_ylabel("Picks (%)")
    axc[1].set_yticklabels([])
    up[0].set_yticklabels([])
    up[1].set_ylabel("Best CO$_2$ uptake (mol/kg)")
    for y, label in ((1.43, "Method"), (1.18, "Approach")):
        axc[1].text(1.03, y, label, ha="left", va="center", transform=axc[1].transAxes)

    # Each panel names its own series, boxed in the corner its data leave empty.
    box = dict(frameon=True, fancybox=False, framealpha=1, handlelength=1.6, borderpad=0.5, borderaxespad=0.6)
    methods = [Patch(color=col, label=name) for name, col in METHODS.values()]
    modes = [Line2D([], [], color=INK, ls=ls, lw=1.2, label=name) for name, ls in MODES.values()]
    for ax, handles, loc in ((axa, methods, "upper left"), (axb, methods + modes, "upper right")):
        ax.legend(handles=handles, loc=loc, **box).get_frame().set(edgecolor=INK, linewidth=0.5)
    # c's two panels share one key, beside them: neither has a corner the stacks leave empty.
    axc[1].legend(handles=[Line2D([], [], color=INK, lw=1.2, label="Best found")]
                  + [Patch(color=c, label=k) for k, c in reversed(KINDS.items())], loc="center left",
                  bbox_to_anchor=(1.2, 0.5), **{**box, "borderaxespad": 0}).get_frame().set(edgecolor=INK,
                                                                                            linewidth=0.5)

    fig._phd_letters = [(ax, ax.set_title(k, loc="left", fontsize=SIZE, fontweight="bold", pad=36 if k == "c" else 6))  # type: ignore[attr-defined]
                        for k, ax in (("a", axa), ("b", axb), ("c", axc[0]))]
    phdstyle.save(fig, a.out)
    print(f"random search: {rnd.mean():.2f} +/- {rnd.std(ddof=1) / np.sqrt(len(rnd)):.2f} evaluations "
          f"over {len(rnd)} seeds, {int((rnd < BUDGET).sum())} reach the target")
    print("acceleration to top-1% (factor, error):")
    for (meth, mode), (v, e) in sorted(acc.items()):
        print(f"  {meth:14s} {mode:9s} {v:.2f} ± {e:.2f}")
    print(f"wrote {a.out} (.svg, .pdf and .png)")


if __name__ == "__main__":
    main()
