# Batched MOF campaign (Figure 5)

The data behind Figure 5 (`aobench.fig5_paper`). It comes from the MAT-5 (`mat_5_25`) campaigns in
batches of four MOFs: Cheapest Lunch against an LLM that picks each batch itself ("LLM optimizer"),
each in black-box and grey-box mode, five seeds each, with 100 evaluations per run. The runs were
made on the Killarney cluster, outside this repository; each folder's `plot_metadata.json` lists
the source run paths. The data was received as `fig_5.zip` on 2026-12-09 (md5
`d28db7e6f7c94d2d60204866a6139d25`) and is stored here as it arrived, with each folder's README.

| Folder | Panel | Contents |
| --- | --- | --- |
| `acceleration/` | a, c | Evaluations to a top-1% MOF per run, the random-search baseline (three runs) and the four bars; c classifies the grey-box picks in its `evaluations.csv` |
| `cost/` | b | Model calls with their cost, and the mean regret against cumulative cost |
| `exploration/` | none | One grey-box seed per method: each batch's spread in descriptor space and Cheapest Lunch's optimizer blocks (an earlier panel c) |

Regret and uptake are in mol/kg of CO₂, and cost in USD.

Figure 5 does not use the three random-search runs or `bar_values.csv` as its baseline. It
simulates 100 random-search runs on the same pool (`benchmark/graybox/pool/mat_5.csv`, row for
row) and checks that seeds 0–2 match the three archived runs.
