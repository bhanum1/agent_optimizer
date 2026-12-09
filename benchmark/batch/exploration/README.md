# MAT-5 gray-box batch exploration data

These files reproduce the data shown in `mat5_gray_box_batch_exploration_colored_blocks_seed_1.pdf`. Both gray-box runs used seed 1, with 100 evaluations per model in 25 batches of four MOFs.

| File | Contents |
| --- | --- |
| `evaluations.csv` | The 200 completed evaluations in campaign order, with MOF IDs, measured CO₂ uptake in mol/kg, the 26 original descriptors, batch assignments, and the best-MOF flag. The candidate pool index is zero-based. CheapestLunch evaluations also include their optimizer block. |
| `descriptor_scaling.csv` | The minimum and maximum of each descriptor across the full MAT-5 candidate pool. These values reproduce the descriptor scaling from the 200 exported evaluations. |
| `batches.csv` | The 50 batch rectangles with their axis bounds, MOF IDs, unnormalized spread, exploration and exploitation percentages, displayed fill color, and best-MOF star position. |
| `optimizer_blocks.csv` | The six CheapestLunch blocks with their original method keys, displayed labels, axis bounds, batch ranges, mean batch exploration, and fill and text colors. |
| `plot_metadata.json` | Source run paths, model headings, best MOF IDs and uptake, the purple color scale, and dashed guide positions. |

## Calculation

1. Min–max scale each descriptor using the corresponding full-pool minimum and maximum from `descriptor_scaling.csv`.
2. For each batch, calculate the centroid of the four scaled MOFs. Average the 104 absolute deviations from the centroid across the four MOFs and 26 descriptors to get the batch spread.
3. Divide each batch spread by the largest spread across the same model's 25 batches and multiply by 100. Exploitation is 100 minus exploration.
4. For each CheapestLunch block, take the arithmetic mean of the exploration percentages of its batches. Apply the same color scale to these means and to the individual batch percentages.
5. Place the star at the center of the batch containing the highest observed uptake for that model. The first occurrence is used if there is a tie.

Evaluation numbers and batch numbers start at 1. The rectangle bounds `x_start` and `x_end` are cumulative evaluations before and after each batch or block. For example, the first batch spans 0–4 and contains evaluations 1–4. The stored hex colors give the plotted colors rounded to 8-bit RGB. The RGBA anchors and lookup table size in `plot_metadata.json` specify the full color scale.
