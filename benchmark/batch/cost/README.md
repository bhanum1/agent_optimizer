# MAT-5 regret versus model cost

Data for `mat5_performance_cost.pdf`. The figure compares CheapestLunch and LLM optimizer in black-box and gray-box modes. Each of the four settings has five seeds and 100 evaluations per seed.

| File | Contents |
| --- | --- |
| `evaluations.csv` | All 2,000 MOF evaluations, with evaluation and batch order, the associated model call, MOF ID, and CO₂ uptake in mol/kg. |
| `model_calls.csv` | All 320 logged model calls, including individual and cumulative cost in USD, the number of evaluations added, and the best uptake and regret after each call. |
| `plot_curves.csv` | The exact 225 points shown across the four curves, including mean regret, standard error, shading limits, and line styles. Use this file to redraw the figure directly. |
| `plot_metadata.json` | Reference maximum uptake, source run paths, axis labels and limits, and plot settings. |

## Reproducing the curves

Join evaluations to costs on `model`, `mode`, `seed`, and `model_call`. Candidate pool indices are zero-based. Evaluation, batch, and model call numbers are one-based within a run.

Accumulate the recorded call costs in order. CheapestLunch uses the logged call cost and LLM optimizer uses the recorded estimated list cost. Rejected calls accrue cost but add zero evaluations. Best uptake and regret are blank until the first completed evaluation.

At each call, subtract the highest CO₂ uptake observed so far in that run from the reference maximum in `plot_metadata.json`. Align the five seed histories to the union of their logged cumulative cost values for each model and mode. Start at the first cost at which all five seeds have a finite regret. At each cost, carry forward each seed's most recent regret at or below that cost, including after that seed finishes. The plotted line is the arithmetic mean across seeds. The band is the mean plus or minus one standard error, with standard error calculated as the sample standard deviation divided by the square root of five.

Draw both the line and the band as post-aligned steps. The y-axis starts at zero, so any part of the lower band below zero is clipped by the plot boundary.
