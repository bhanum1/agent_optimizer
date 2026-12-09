# MAT-5 batch acceleration by information mode

Data for `mat5_batch_acceleration_by_mode.pdf`. The plot compares CheapestLunch and LLM optimizer in black-box and gray-box settings. Each setting has five seeds per model. All four bars use the same three archived random-search runs as the baseline.

| File | Contents |
| --- | --- |
| `evaluations.csv` | All 2,300 evaluations in the 23 runs, including candidate IDs, MOF IDs, CO₂ uptake in mol/kg, and threshold flags. Candidate pool indices start at zero. Evaluation and batch numbers start at one. |
| `run_results.csv` | One row per run, with source path, threshold-hit status, first matching evaluation, first matching batch, and the evaluation count used in the plot. |
| `bar_values.csv` | The four plotted bars, including all means and standard errors, exact acceleration factors and error bars, and plotting coordinates and colors. |
| `plot_metadata.json` | The exact uptake threshold, batch size, budget, baseline statistics, and axis settings. |

## Reproducing the calculations

The threshold is the 99th percentile of CO₂ uptake across the full MAT-5 candidate pool. A run hits the threshold when it evaluates a candidate whose uptake is at least that value. Evaluations are counted through the end of the first batch containing such a candidate. For the archived random-search runs, every four consecutive evaluations are treated as a batch for this calculation. A run that never reaches the threshold contributes the full budget of 100 evaluations. Its first-hit fields are blank.

For each group, compute the mean evaluation count and its standard error using the sample standard deviation divided by the square root of the number of seeds. Divide the random-search mean by the model's mean to obtain the acceleration factor. The plotted error-bar half-width is the acceleration factor multiplied by the square root of the sum of the squared relative standard errors of those two means.

To redraw directly from `bar_values.csv`, draw each bar at `bar_x_center` from `bar_base` to `acceleration_factor`. Draw its error bar from `error_bar_lower` to `error_bar_upper`. Use the logarithmic y-axis and legend order in `plot_metadata.json`.
