# Figures

The paper's figures (2 to 4; Figure 1 is drawn elsewhere) and the supplementary benchmark
figures, kept in git. Colours come from the house palette (`phdstyle`, "Violet & teal"; the
`figures` dependency group), mapped to methods in `aobench.figures.METHODS`.

Each supplementary folder has `regret` (mean log₁₀
regret per task, ±1 standard error) and `rank` (average rank over tasks, with each
task's rank behind it), as PDF and PNG.

| Folder | What | Seeds |
|---|---|---|
| `baselines/` | the eight baselines | 0–9 |
| `opus_high/` | the agent on Claude Opus 5.5, effort high, against the baselines | 0–4 |
| `sonnet_medium/` | the agent on Claude Sonnet 5.5, effort medium, against the baselines | 0–2 |

The agent figures use only the seeds the agent ran (`--seeds`), so every method is
compared on the same instances. To redraw them from the run folders:

```bash
.venv/bin/python -m aobench.figures --runs benchmark/runs/main --out benchmark/figures/baselines
.venv/bin/python -m aobench.figures --runs benchmark/runs/main benchmark/runs/opus_high --out benchmark/figures/opus_high --seeds 5
.venv/bin/python -m aobench.figures --runs benchmark/runs/main benchmark/runs/sonnet_medium --out benchmark/figures/sonnet_medium --seeds 3
```

`fig2/` is Figure 2 of the paper, against seeds 0–4, as SVG (the copy to edit by hand), PDF and PNG. The log₁₀ regret ratio is log₁₀ of
a method's regret divided by the best method's on the same instance (0 = best). (a) A
2-D slice of each task's landscape through the optimum of the seed-0 instance, as
observed, with insets on the two 1%-noise tasks showing that noise at the scale of a
finite-difference step;
(b) each optimizer's final ratio per task (mean over seeds, ± one standard error over seeds), each cell
titled by the kind of method (Gradient-Based, Local Solving, Evolutionary, Gaussian; Cheapest Lunch,
Rule Based, MAB, RL Policy) with the method itself in parentheses under it, coloured by size on panel a's scale -- the key in
standing at row b's right edge reads for both: the bare ramp, worst at the top and best at
the bottom, named at each end and carrying no numbers, because only panel b's colours are on
a fixed scale while panel a's landscapes are stretched to each task's own range (row b gives
up the strip it stands in, so the key's words end where every other row does; `--cbar` moves
it: `right_b`, `below_b`, `below_a`, `wide`, `right_a`, `corner`) -- its
the baselines on the left and the planners (the agent, NGOpt, the UCB bandit and RL-DAS)
on the right, split by a dashed rule, and a task a method was best on drawn as a short stub
in the optimum's colour; (c) with the agent (Opus 5.5, effort xhigh), the spread of each
method's final ratio over the six tasks (each task's ratio its mean over seeds) as a box with
whiskers to the best and worst task, sorted by the worst task (`--panel-c bars` gives the mean
over tasks ± one standard error instead); (d) the ratio against the fraction of the budget spent, averaged over
tasks and seeds, each method with a band of one standard error over tasks (`--bands agent`
keeps only the agent's; `--panel-d profile` draws instead a performance profile of the final
ratios over the 30 task-seed instances). SMAC and Shiwa are left out: CMA-ES beats SMAC on every task. To redraw:

```bash
.venv/bin/python -m aobench.fig2 --runs benchmark/runs/main --agent benchmark/runs/opus_xhigh --seeds 5 --out benchmark/figures/fig2
```

`fig3/` is Figure 3 of the paper (`aobench.fig3_paper`), in the house style (Helvetica; panel b
has its own legend), as SVG, PDF and PNG: (a) every key decision's %
reduction in regret AUC against its counterfactual (`aobench.decision_auc`), one violin per
planner, with its median; (b) one Opus xhigh decision (`few_evals_10d` seed 1, evaluation 120): the campaign's
regret with the decision's counterfactual and the best baseline, and its reasoning condensed
from `decisions.md`; (c) the share of Opus high's evaluations in each optimizer family, by the
budget it was told (`aobench.families`), the families named on the right axis, the bars on the same budget axis as (d); (d) Opus high's scaled regret against the fraction of
the full budget spent, one curve per budget, each named by its budget, with the baselines'
full-budget finals as named dots on the full budget's line (`aobench.fig3d`). The task (a 10-D sphere, 1% noise, 300
evaluations) is for the caption. A counterfactual rewinds the
campaign to the decision, replaying its noise draws, and runs the optimizer it replaced on to
the end of the budget (`aobench.counterfactual`). It reads the AUC tables in
`benchmark/runs/counterfactual_merged` and `benchmark/runs/counterfactual_xhigh`. To redraw:

```bash
.venv/bin/python -m aobench.fig3_paper --out benchmark/figures/fig3/fig3_paper
```

`fig4/` is Figure 4 of the paper: the same agent on real discovery pools, with and without
the variable descriptions (black box and grey box). (a) The acceleration factor over
random search to a top-1% candidate, on four tasks of the grey-box campaign. The baseline
bar is the best classical optimizer the task carries, picked after the fact, so it is a
generous comparator, and it floors at 1x: where that optimizer is slower than random
search, random search is what a practitioner would have run. `rct_2` is left out (it is
multiobjective, so there is no single column to take a percentile of), and so is `btch`,
methane coupling, the one task where the variable descriptions do not
help. The target has to be a demanding one — at top 5% random search already arrives in 11 to 34 experiments on
most of these pools, and every method's initial design finds it by luck (`--top` shows
this). (b) One of those campaigns in the form of Figure 3, sharing
its card panel (`aobench.fig3.cards`): MOF discovery (`mat_5` seed 1), the agent's key
decisions quoted from the run's `decisions.md`, against what they bought. The middle step of
the loop is named "Reason from Chemistry" there and its two lines are shaded as the domain
knowledge they are: the observations are scores, but the inference drawn from them is
chemistry, and that is what picks the next design. The curves are the two agent arms, each
decision forking into a dashed counterfactual as in Figure 3: the optimizer the agent was
running, carried on to the end of the budget instead of the one it switched to. Those are
measured by `aobench.graybox_branches` against the collaborators' repository, which holds the
pool features and the agent's own block scripts (this one does not), and committed as
`benchmark/graybox/branches/mat_5_seed1.csv`, which the figure reads; the module validates
itself by replaying the block that did run, which reproduces the campaign's picks exactly.
On this campaign both decisions are faster convergence: the first reaches 0.16 mol/kg 7
evaluations sooner (eval 76, not 83), though the optimizer it replaced finds the optimum at
eval 86 as well, by a different route; the second reaches the optimum 14 evaluations sooner
(eval 86, not 100). The
results they read live in `benchmark/graybox/`, and the pool labels used for the cut are in
`benchmark/graybox/pool/` (offline scoring only; no agent sees them). To redraw:

```bash
.venv/bin/python -m aobench.fig4 --out benchmark/figures/fig4
```

`fig4/fig4_paper` is a draft of the paper's Figure 4 layout. (a) The two settings as a
cartoon; (b) the acceleration bars above, in the figure's colours; (c) a t-SNE of the agent's
decision-log windows over four tasks (`aobench.reasoning_embed`), with callouts quoting single
windows verbatim: one black-box window from the cloud all tasks share, one grey-box window per
task cluster (window ids in `CALLOUTS`). The t-SNE table,
`benchmark/runs/reasoning_embed/decisions_4tasks_w128_s64/windows.csv`, is not in git. To redraw:

```bash
.venv/bin/python -m aobench.fig4_paper --out benchmark/figures/fig4/fig4_paper
```
