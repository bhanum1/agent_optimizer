"""Which kinds of optimizer the agent used, and how that changes with the budget: every block of
every campaign put in a broad family by what its script does (read from the scripts themselves, not
their names), and each family's share of all evaluations drawn as a grid, one column per run
(budget): a square per share, its area the share, coloured by the family's group, with and without
the shares written on them. Every column sums to 1.

    python -m aobench.families --runs benchmark/runs/opus_high_b10 benchmark/runs/opus_high \
        --seeds 3 --out benchmark/figures/families/opus_budget
    python -m aobench.families --runs benchmark/runs/sonnet_medium --out benchmark/figures/families/sonnet_medium

A run's column is labelled by its budget: `<name>_bNN` is NN% of each task's budget, any other run
100%; a run named for another reasoning effort than high (`opus_xhigh`) has it under the budget, and
its column goes to the right of the high one at the same budget. Blocks that are lists of points the agent worked out itself are put in a family by their label
(a Sobol design, repeated measurements, a finite-difference stencil, or other chosen points).
A family's share is its evaluations over all evaluations of the run's campaigns.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .counterfactual import workspace  # noqa: E402
from .figures import STYLE  # noqa: E402

FAMILIES = [  # in the order drawn, top to bottom
    "CMA-ES",
    "Trust-region BO",
    "Global BO",
    "Quadratic model",
    "Finite differences",
    "Local search",
    "Initial design",
    "Repeats",
    "Other points",
]
# Each script, by what its source does. Scripts of the two runs that share a name are the same
# kind except focus.py: Opus's is a local GP, Sonnet's samples around its elite points. The
# valley_* and follow.py fit a parametric valley model, so go with the quadratic models; GP-BO
# confined to a box or a face of the box (localgp, localei, plateau_ts) counts as trust-region BO.
# A quadratic trend with a GP on its residuals (ellbo, ellexp, lotto) goes with the quadratic
# models; race re-measures given candidates, so it counts as repeats.
SCRIPTS = {
    "CMA-ES": "cmaes cma2 cma5 cma_ipop cma_local cma_seeded cma_white cma_x cmaell cmaes2 cmar cmar2 "
              "cmar3 cmar4 face_cma ipopcma mscma cmab cmaloc cmals cmaopt cmaq ipop opt polish cma_opt "
              "cma_log cma_raw cmalocal cma_fine cmashaped multiwell lqcma lqcma2 lqcma3 wcma cmaes_t cmaw cmamulti ipop_cma",
    "Trust-region BO": "turbo turbo2 turbo3 turbo_gp turbo_m rturbo basin explore focus focus2 "
                       "local_gp tr_gp gp_tr gptr vts mtr multibasin multibasin2 lbo "
                       "ltr turbo_bo turbo_log envtr trbo turbo_nei turbo_ei gp_turbo gp_turbo2 "
                       "trqgp trqgp2 localgp localei wturbo plateau_ts vbo vloc "
                       "bo2 bo3 logts tr turbom local lgp gpbo_tr tsharvest gpbox hop hop2 tr_ei "
                       "turbo_gp2 turbo_gp3 localbo gpbo3 gpbo4 trgp trgp2 trgp3 turbo_far bo_ts bo_local "
                       "bo_plateau valley_bo gpsub trmulti trlocal gpbo_clip gpbo_local ts_local gplocal "
                       "basins floorts multiregion boxbo mturbo turbo_ts turbo_rot wtr2 rtr msrtr explore2 lfs basin_explore "
                       "valley_refine floor_gp floor2 multi turbo_m2 turbo_m3 logei ripple_bo floor_bo floor_bo2 tube_ts",
    "Global BO": "bo gp_bo gp_ei gpbo gpbo_w gpbo_x gpbo_min gpbo_explore gpts gpx gts robo "
                 "gpbo2 bo_log qgp_bo final_pi gbo drawei envei gpei gpbo_c qgp gp_lcb "
                 "qgpbo gpbo_log gplcb gp_ei_min env_bo gpbow gpbo_copula gpbo_fixed slabbo basin_ts gp_explore endgame "
                 "final gp_alt eibo",
    "Quadratic model": "bobyqa bobyqa_replay bobyqa_white qtr tqr tlq trquad trquad2 trquad3 "
                       "quadtr quad_tr quadlocal quadstep lq localtr floorprobe quad qlocal sepquad "
                       "valley_ts valley_lw sphere_refine bobyqa2 bobyqa3 bobyqa4 bq follow "
                       "quadopt qrefine valley_opt qtr2 qtr3 quadts localquad polytr locquad "
                       "sphere lotto ellbo ellexp wbobyqa mstart zbobyqa zbobyqa2 msbobyqa floorprobe2 rsm rsm2 rsm3 "
                       "tr_quad tr_valley lqtr qpol spol spol2 qpolish qpolish2 qnpolish ulpfit polish2 polish3 "
                       "qnewton fdquad quad_opt fine_opt qts bowlts bowlts2 logquad fsbo plane_bo sheetbo valleybo "
                       "bo_quad",
    "Finite differences": "newton fdnewton axref newton_axis newton_auto newton_fd fdgrad fdgrad2 bfgs_replay "
                          "msbfgs bfgs_sub valley_map floorline",
    "Local search": "elite ls ls2 es pattern compass recenter shell floor floorfill jitter_top",
    "Initial design": "sobol fill hedge explore_adapt",
    "Repeats": "race",
}
BY_SCRIPT = {s: f for f, names in SCRIPTS.items() for s in names.split()}
SONNET = {"focus": "Local search"}
# Opus xhigh scripts whose names other runs use for another kind: its floor and robo are local GP-BO,
# polish a quadratic Newton polish, gts and gpei a parametric or quadratic-trend surrogate.
XHIGH = {"floor": "Trust-region BO", "robo": "Trust-region BO", "polish": "Quadratic model",
         "gts": "Quadratic model", "gpei": "Quadratic model"}
POINTS = [  # label of a list of points -> family, first match
    (r"sobol|lhs|maximin|explore|^init$", "Initial design"),
    (r"rep|noise", "Repeats"),
    (r"newton|fd|stencil|axi|quad", "Finite differences"),
]


def family(block: dict, run: str) -> str:
    name = Path(block["script"]).stem
    if block["script"] == "points":
        return next((f for p, f in POINTS if re.search(p, block["label"])), "Other points")
    if run.startswith("sonnet") and name in SONNET:
        return SONNET[name]
    if "xhigh" in run and name in XHIGH:
        return XHIGH[name]
    if name == "gpbo" and block.get("args", {}).get("tr"):
        return "Trust-region BO"
    if name not in BY_SCRIPT:
        raise KeyError(f"{run}: script {block['script']} has no family; add it to SCRIPTS")
    return BY_SCRIPT[name]


def shares(runs: Path, seeds: int | None = None) -> tuple[Counter, int]:
    """Evaluations per family over the run's campaigns (seeds below `seeds` only, if given)."""
    evals, campaigns = Counter(), 0
    for t in sorted(p.name for p in runs.iterdir() if (p / "agent").is_dir()):
        for s in sorted((runs / t / "agent").glob("seed_*.csv")):
            seed = int(s.stem[5:])
            if seeds is not None and seed >= seeds:
                continue
            proj = workspace(runs, t, seed) / ".agentoptimizer"
            with open(proj / "data.csv", newline="") as f:
                per = Counter(r["block"] for r in csv.DictReader(f))
            for b in sorted((proj / "blocks").glob("*.json")):
                j = json.loads(b.read_text())
                evals[family(j, runs.name)] += per.get(str(j["block"]), 0)
            campaigns += 1
    return evals, campaigns


def budget(runs: Path) -> int:
    m = re.search(r"_b(\d+)$", runs.name)
    return int(m.group(1)) if m else 100


def label(runs: Path) -> str:
    """A column's label: its budget, and its reasoning effort when that is not the default (high)."""
    m = re.search(r"_(xhigh|max|medium|low)(?:_|$)", runs.name)
    return f"{budget(runs) / 100:g}" + (f"\n{m.group(1)}" if m else "")


GROUPS = [  # families drawn together, one colour each (Okabe-Ito)
    ("#D55E00", ["CMA-ES"]),
    ("#0072B2", ["Trust-region BO", "Global BO"]),
    ("#009E73", ["Quadratic model", "Finite differences", "Local search"]),
    ("#8C8C8C", ["Initial design", "Repeats", "Other points"]),
]


def grid(ax, columns: list[tuple[str, np.ndarray]], vmax: float, numbers: bool, s: float = 1.0,
         fontsize: float = 7, key: bool = True) -> tuple[float, float]:
    """Draw the grid into `ax` in inch units (s scales every length), and return its width and height
    in inches, the key included, so the caller can size the axis to fit: a row per family used
    anywhere, a column per budget, each share a square whose area is the share, coloured by the
    family's group, on a faint line that carries the row across budgets."""
    P = {f: np.array([p[FAMILIES.index(f)] for _, p in columns]) for f in FAMILIES}
    rows, y, ys = [], 0.0, []  # (family, colour) and the top of its row, in inches
    rh, gap = 0.3 * s, 0.12 * s
    for colour, fams in GROUPS:
        used = [f for f in fams if P[f].sum() > 0]
        for f in used:
            rows.append((f, colour))
            ys.append(y)
            y += rh
        if used:
            y += gap  # a gap between groups
    height = y - gap
    cw, smax = 0.52 * s, 0.27 * s  # column width; side of the square of share vmax (inches)
    width = cw * len(columns)
    full = width + (0.85 * s if key else 0)
    ax.set_xlim(0, full)
    ax.set_ylim(height, 0)
    xs = cw * (np.arange(len(columns)) + 0.5)
    small = fontsize - 1
    for (f, colour), top in zip(rows, ys):
        yc = top + rh / 2
        ax.plot([xs[0], xs[-1]], [yc, yc], color="#E6E6E6", lw=0.6, zorder=0)
        for x, v in zip(xs, P[f]):
            if v <= 0:
                ax.plot(x, yc, "o", ms=1.2, color="#C8C8C8", zorder=1)
                continue
            side = smax * np.sqrt(min(v, vmax) / vmax)
            ax.add_patch(plt.Rectangle((x - side / 2, yc - side / 2), side, side, facecolor=colour,
                                       edgecolor="none", zorder=2))
            if numbers:
                label = f"{100 * v:.0f}" if v >= 0.005 else "<1"
                if side > 0.16 * s:
                    ax.text(x, yc, label, ha="center", va="center", fontsize=small, color="white", zorder=3)
                else:
                    ax.text(x + side / 2 + 0.025 * s, yc, label, ha="left", va="center", fontsize=small, zorder=3)
    ax.set_xticks(xs, [c for c, _ in columns])
    ax.set_yticks([top + rh / 2 for top in ys], [f for f, _ in rows])
    ax.tick_params(length=0, pad=2.5, labelsize=fontsize)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Relative Budget", fontsize=fontsize + 0.5, labelpad=3)
    if key:  # key to the sizes, on the right
        kx = width + 0.3 * s
        ax.text(kx - 0.14 * s, 0.02 * s, "Share of\nevaluations", ha="left", va="top", fontsize=small + 0.5,
                clip_on=False)
        for k, v in enumerate([0.05, 0.2, 0.5]):
            side, yc = smax * np.sqrt(v / vmax), (0.55 + 0.36 * k) * s
            ax.add_patch(plt.Rectangle((kx - side / 2, yc - side / 2), side, side, facecolor="none",
                                       edgecolor="black", lw=0.5, clip_on=False))
            ax.text(kx + smax / 2 + 0.04 * s, yc, f"{100 * v:.0f}%", ha="left", va="center", fontsize=small,
                    clip_on=False)
    return full, height


def draw(columns: list[tuple[str, np.ndarray]], out: Path, vmax: float, numbers: bool, note: str = ""):
    """The grid as a figure of its own (see grid)."""
    plt.rcParams.update(STYLE)
    plt.rcParams.update({"text.color": "black", "axes.labelcolor": "black",
                         "xtick.color": "black", "ytick.color": "black"})
    probe = plt.figure()
    width, height = grid(probe.add_subplot(), columns, vmax, numbers)
    plt.close(probe)
    left, bottom, right = 1.05, 0.5, 0.0
    W, H = left + width + right, bottom + height + 0.08
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, bottom / H, width / W, height / H])
    grid(ax, columns, vmax, numbers)
    if note:
        fig.text(left / W, 0.02, note, ha="left", va="bottom", fontsize=6)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def columns(runs: list[Path], seeds: int | None = None, verbose: bool = True):
    """(label, shares) per run, ordered by budget, and a note naming any partial column."""
    found = []
    for r in sorted(runs, key=budget):
        evals, n = shares(r, seeds)
        total = sum(evals.values())
        found.append((r, n, np.array([evals[f] / total for f in FAMILIES])))
        if verbose:
            print(f"{r.name} ({budget(r)}%): {n} campaigns, {total} evaluations")
            for f, v in zip(FAMILIES, found[-1][2]):
                print(f"  {f:20s} {100 * v:5.1f}%")
    full = max(n for _, n, _ in found)
    # A column with fewer finished campaigns than the others is marked as partial.
    cols = [(label(r) + ("*" if n < full else ""), v) for r, n, v in found]
    partial = [f"{label(r)}: {n} of {full}".replace("\n", " ") for r, n, _ in found if n < full]
    note = f"* Partial data ({'; '.join(partial)} campaigns finished)" if partial else ""
    return cols, note


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="one column each, ordered by budget")
    p.add_argument("--seeds", type=int, help="only seeds below this, so every column has the same campaigns")
    p.add_argument("--out", type=Path, required=True,
                   help="file name without extension; <out>_plain is the same without the numbers")
    p.add_argument("--vmax", type=float, default=0.6, help="share drawn as the largest square (the same for every figure)")
    a = p.parse_args(argv)
    cols, note = columns(a.runs, a.seeds)
    draw(cols, a.out, a.vmax, True, note)
    draw(cols, a.out.with_name(a.out.name + "_plain"), a.vmax, False, note)


if __name__ == "__main__":
    main()
