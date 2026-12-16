"""Exploratory: our Phase 1 trajectory over Edison's, not a paper figure.

`edison_curves.json` holds the AlphaEvolve and AGAE mean curves digitised from
Figure 1 of the Edison report (600 dpi render; x from the eight tick marks and y
from the 45 and 30 gridlines, both fits with residuals under 1 px).
`ours_traj.json` is the 100 candidates of the `cluster3` campaign in evaluation
order. Run from the repository root, which has `phdstyle`:

    .venv/bin/python benchmark/retrosynthesis/analysis/overlay.py
"""

import json
from pathlib import Path

import phdstyle

HERE = Path(__file__).resolve().parent
EDISON_BEST = 45 + 0.93  # the report's Phase 1 endpoint, best of three trials
THEIRS = (("ae", "amber", "AlphaEvolve (Edison), mean of 3 trials"),
          ("agae", "teal", "AGAE (Edison), mean of 3 trials"))


def load():
    curves = json.load(open(HERE / "edison_curves.json"))
    rows = json.load(open(HERE / "ours_traj.json"))
    best, ours = None, []
    for i, r in enumerate(rows, 1):
        if best is None or r["fitness"] > best["fitness"]:
            best = r
        ours.append((i, best["solved"] + best["fitness"]))
    return curves, ours


def panel(ax, curves, ours, xmax):
    ox = [c for c, _ in ours if c <= xmax]
    oy = [v for c, v in ours if c <= xmax]
    ax.plot(ox, oy, color=phdstyle.primary, lw=1.2, label="CheapestLunch, 1 trial")
    ax.plot(ox[-1], oy[-1], "o", color=phdstyle.primary, ms=3)
    for key, colour, label in THEIRS:
        x, y = curves[key]["x"], curves[key]["y"]
        n = sum(1 for c in x if c <= xmax)
        ax.plot(x[:n], y[:n], color=phdstyle.colors[colour], lw=1.2, label=label)
    ax.axhline(EDISON_BEST, color=phdstyle.neutral["reference"], lw=0.8, ls=(0, (4, 3)))
    ax.set_xlabel("Candidate number")
    ax.set_ylabel(r"$F_\mathrm{solved} + F_\mathrm{score}$")
    ax.set_ylim(28, 48)
    ax.set_yticks([30, 35, 40, 45])
    ax.annotate("Edison best trial", (xmax, EDISON_BEST), xytext=(-2, 3),
                textcoords="offset points", ha="right", va="bottom")


def main():
    curves, ours = load()
    phdstyle.use()
    fig, axd = phdstyle.figure("ab", aspect=0.42)
    panel(axd["a"], curves, ours, 1900)
    panel(axd["b"], curves, ours, 150)
    axd["a"].set_xticks([0, 500, 1000, 1500])
    axd["b"].set_xticks([0, 50, 100, 150])
    phdstyle.legend(fig)
    print(phdstyle.save(fig, HERE / "edison_overlay", overwrite_edits=True))


if __name__ == "__main__":
    main()
