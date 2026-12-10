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
(c) One grey-box run per method (seed 1), side by side: each batch coloured by how spread its
    four MOFs are in descriptor space, as a share of that run's widest batch (exploration), with
    the best MOF's batch starred. Cheapest Lunch's batches sit under the optimizer blocks it wrote,
    named in short in white boxes (BLOCK_NAMES): the strip under them already shows each block's
    exploration, and text never sits on a coloured fill.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import phdstyle  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402

DATA = Path("benchmark/batch")
POOL = Path("benchmark/graybox/pool/mat_5.csv")  # the same 8540 MOFs, row for row
BATCH, BUDGET = 4, 100
METHODS = {"CheapestLunch": ("Cheapest Lunch", phdstyle.primary),
           "LLM optimizer": ("LLM optimizer", phdstyle.colors["amber"])}
MODES = {"Black box": ("Black box", "-"), "Gray box": ("Grey box", "--")}
INK, REF, GRID = phdstyle.neutral["text"], phdstyle.neutral["reference"], phdstyle.neutral["grid"]
F = phdstyle.palette["fonts"]
SIZE = F["size"]  # one size for all text; only the panel letters are bold
# Exploration in panel c: the house sequential map, light (a tight batch) to dark (a spread one),
# truncated so a tight batch is not paper-white. A square-law norm keeps the dark end for the
# widest batches: the median batch (45%) sits in the light half rather than mid-scale.
SCALE = LinearSegmentedColormap.from_list("scale", plt.get_cmap("phd_sequential")(np.linspace(0.08, 0.9, 256)))
NORM = PowerNorm(2, 0, 100)
W, H = phdstyle.figsize("double", 1)[0], 4.6
# Panel c's optimizer blocks, by optimizer_key in optimizer_blocks.csv: short enough for a 12-evaluation
# block at half the figure's width (about five characters a line at the house size).
BLOCK_NAMES = {"kmeans_init": "Initial\ndesign", "gp_rank_qlogei": "GP\nEI", "gp_rank_qlogei_2": "GP\nEI",
               "gp_sub11_qlogei": "11-D\nGP", "gp_ens_ml_all_qlogei": "2 GPs\nEI",
               "gp_ens3_exploit_ucb": "3 GPs\nUCB"}  # inches; the axes below are placed in inches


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


def _ink(rgba):
    """Black or white, whichever reads on this fill (the star marking the best batch)."""
    r, g, b = rgba[:3]
    return INK if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white"


def batches(ax, folder: Path, meth: str, meta: dict):
    """One run: the batches as a strip, and above it what decided them."""
    rows = [r for r in _rows(folder / "batches.csv") if r["model"] == meth]
    for r in rows:
        x0, x1 = float(r["x_start"]), float(r["x_end"])
        ax.add_patch(Rectangle((x0, 0), x1 - x0, 1, fc=SCALE(NORM(float(r["exploration_pct"]))), ec="white",
                               lw=0.6))
        if r["mark_with_star"] == "1":
            fill = SCALE(NORM(float(r["exploration_pct"])))
            ax.plot(float(r["star_x"]), 0.5, "*", ms=5.5, color=_ink(fill), mew=0, zorder=4)
    box = {"boxstyle": "round,pad=0,rounding_size=0.12", "fc": "white"}
    if meth == "CheapestLunch":
        header = "LLM designs optimizer blocks"
        for b in _rows(folder / "optimizer_blocks.csv"):
            x0, x1 = float(b["x_start"]), float(b["x_end"])
            ax.add_patch(Rectangle((x0 + 0.4, 1.35), x1 - x0 - 0.8, 1.5, fc="white", ec=METHODS[meth][1],
                                   lw=0.8))
            ax.text((x0 + x1) / 2, 2.1, BLOCK_NAMES[b["optimizer_key"]], ha="center", va="center",
                    linespacing=1.05)
        for x in meta["optimizer_block_guide_x"]:
            ax.plot([x, x], [1.0, 1.35], ls=(0, (2, 2)), color=REF, lw=0.6)
    else:
        header = "LLM selects next batch"
        ax.add_patch(Rectangle((0.4, 1.35), 99.2, 1.5, fc="white", ec=METHODS[meth][1], lw=0.8))
        ax.text(50, 2.1, "Chosen from the LLM's\npretrained knowledge", ha="center", va="center",
                linespacing=1.05)
    ax.add_patch(FancyBboxPatch((0, 3.0), 100, 0.7, ec=METHODS[meth][1], lw=0.8, **box))
    ax.text(50, 3.35, header, ha="center", va="center")
    best = meta["models"][meth]["best_uptake_mol_per_kg"]
    ax.text(50, 3.85, f"{METHODS[meth][0]} (best: {best:.2f} mol/kg)", ha="center", va="bottom")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 3.75)
    ax.set_xticks(range(0, 101, 20))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Evaluations")


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--pool", type=Path, default=POOL)
    p.add_argument("--random-seeds", type=int, default=100)
    p.add_argument("--out", type=Path, default=Path("benchmark/figures/fig5/fig5_paper"))
    a = p.parse_args(argv)
    phdstyle.use()
    fig = plt.figure(figsize=(W, H))

    def inches(x, y, w, h):
        return fig.add_axes((x / W, y / H, w / W, h / H))

    axa = inches(0.55, 2.75, 1.75, 1.45)
    axb = inches(3.0, 2.75, W - 3.05, 1.45)
    axc = [inches(0.8, 0.4, 2.7, 1.45), inches(3.85, 0.4, 2.7, 1.45)]
    cax = inches(6.85, 0.4, 0.1, 1.05)

    rnd = random_search(a.pool, a.random_seeds)
    acc = acceleration(a.data / "acceleration", rnd)
    bars(axa, acc)
    cost(axb, a.data / "cost")
    with open(a.data / "exploration" / "plot_metadata.json") as f:
        meta = json.load(f)
    for ax, meth in zip(axc, METHODS):
        batches(ax, a.data / "exploration", meth, meta)
    # The outer rows named once on the left; the optimizer blocks between them carry their own names.
    axc[0].set_yticks([0.5, 2.1, 3.35], ["Acquired\nMOFs", "Optimizers", "Method"])
    axc[0].tick_params(axis="y", length=0)
    sm = plt.cm.ScalarMappable(norm=NORM, cmap=SCALE)
    cb = fig.colorbar(sm, cax=cax, ticks=[0, 50, 75, 100])
    cb.ax.set_yticklabels(["0%", "50%", "75%", "100%"])
    cb.set_label("Batch exploration")
    cb.outline.set_visible(False)

    # Each panel names its own series, boxed in the corner its data leave empty.
    box = dict(frameon=True, fancybox=False, framealpha=1, handlelength=1.6, borderpad=0.5, borderaxespad=0.6)
    methods = [Patch(color=col, label=name) for name, col in METHODS.values()]
    modes = [Line2D([], [], color=INK, ls=ls, lw=1.2, label=name) for name, ls in MODES.values()]
    for ax, handles, loc in ((axa, methods, "upper left"), (axb, methods + modes, "upper right")):
        ax.legend(handles=handles, loc=loc, **box).get_frame().set(edgecolor=INK, linewidth=0.5)

    fig._phd_letters = [(ax, ax.set_title(k, loc="left", fontsize=SIZE, fontweight="bold", pad=14 if k == "c" else 6))  # type: ignore[attr-defined]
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
