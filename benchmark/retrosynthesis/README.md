# Stock-aware retrosynthesis on Slurm

Run one CheapestLunch trial with **Claude Opus 5.5, extra-high effort, and 100 completed candidate evaluations**. One evaluation runs a scoring function with one set of settings on all 72 ChEMBL targets in Edison’s training panel. The full trial makes 7,200 planner searches. The job submits Opus requests to Vector and runs AiZynthFinder on the allocated **CPU cores**. The locked environment uses the CPU ONNX backend. A GPU allocation can run the job on its host CPUs.

The controller adapts the [CheapestLunch block decision method](../../skills/cheapest-lunch/METHOD.md) to searching over Python programs. On each decision, Opus can write a new ranking function or reuse an earlier one. It can list settings for a block or write an optimizer that chooses the next setting from measurements received so far. Training uses fixed USPTO expansion and filter models, ZINC stock, six reaction steps, and up to 100 search iterations or 600 seconds per target. Fitness uses Edison’s coverage objective in §3.3. A complete function counts once regardless of how many targets it solves. The evaluator also records solved-target counts and search times.

## Set up the checkout

The cluster account needs read access to the private repository, Python 3.11, uv, Slurm, and either Linux bubblewrap with working user namespaces or Apptainer with support for an isolated network namespace. The submitting controller needs HTTPS access to the Vector gateway. The evaluator works offline once the assets are available.

```bash
git clone --branch experiments/stock-aware-retrosynthesis https://github.com/AI4ChemS/cheapestlunch.git
cd cheapestlunch/benchmark/retrosynthesis
uv sync --locked --python 3.11
.venv/bin/python -m unittest -q test_campaign
```

Choose a persistent shared directory for assets and checkpoints. The job defaults to the checkout’s ignored `benchmark/runs/retrosynthesis` directory. To use cluster scratch, set an absolute path in the submitting shell. Download the assets from a node with internet access. The job verifies their checksums on submission.

```bash
export RETRO_ROOT="$SCRATCH/cheapestlunch-retrosynthesis"   # if SCRATCH is set on your cluster
.venv/bin/python prepare_assets.py "$RETRO_ROOT/assets"
```

For bubblewrap, the job uses the locked checkout environment. For Apptainer, build this image on a supported Linux host and set its absolute path before submitting. The same image runs the optimizer and the planner workers.

```bash
apptainer build "$RETRO_ROOT/retro.sif" Apptainer.def
export RETRO_IMAGE="$RETRO_ROOT/retro.sif"
```

## Check one target, then launch

From this directory, submit the real-target check. It loads the stock and models, runs the identity scoring function on one published target through the selected sandbox, and prints a summary in the Slurm output. This check uses zero model calls. Add the cluster's usual `--account` and `--partition` arguments to either submission.

```bash
sbatch run.slurm --check
```

Give the controller **your own Vector key**. For an interactive login shell, the following keeps it out of command history. Alternatively, copy `vector.env.example` to the checkout’s git-ignored root `.env` with permissions 600 and fill in `ANTHROPIC_API_KEY`. The sandbox receives neither the key nor the repository checkout.

```bash
read -rs -p 'Vector API key: ' VECTOR_API_KEY
export VECTOR_API_KEY
echo
sbatch run.slurm
```

The default job requests one node, four CPU cores, 48 GB of RAM, and 24 hours. Each worker holds its own models and stock in memory. Increase the CPU and memory requests together if the cluster has capacity. The same command resumes the trial after a job time limit. Use the same checkout and `RETRO_ROOT`. The controller locks its run directory, checkpoints each finished target, and preserves accepted model decisions.

## Track the run

- `$RETRO_ROOT/opus-xhigh/status.json` records the number of completed candidates and the best measured fitness. It refreshes between blocks. Slurm output reports each completed candidate.
- Each `block-*/` contains the model request, token-usage receipt, experimental decision and Python source. An adaptive block also contains its optimizer. Each `case-*/` contains its settings, target measurements and summary. Working model calls are billed to the cluster user’s Vector account.
- A function that fails to execute receives an invalid result. An infrastructure interruption leaves the current candidate pending for resubmission. To avoid repeated charges, a provider refusal stops the run and records the receipt. The initial local Opus pilot returned a refusal. The Slurm preflight checks planner execution independently of model access.
- If a model request was interrupted or a transient HTTP failure left the last block without `block.json`, inspect its receipt and response first. To retry a confirmed transient failure, move **only that incomplete block** to an archive directory outside `opus-xhigh` and resubmit. This preserves its original cost and request record.

## Compare the training baselines

Run these on an allocated compute node. Use the same worker count, per-target budgets, and model files for all methods. Run `export RETRO_ROOT=../runs/retrosynthesis` first if using the default location.

```bash
.venv/bin/python evaluate.py --assets "$RETRO_ROOT/assets" --out "$RETRO_ROOT/default" --workers 4
uv sync --locked --extra reference --python 3.11
curl -fL https://advances.edisonscientific.com/papers/stock-aware-retrosynthesis.pdf -o "$RETRO_ROOT/edison.pdf"
.venv/bin/python extract_reference.py "$RETRO_ROOT/edison.pdf" "$RETRO_ROOT/edison.py"
.venv/bin/python evaluate.py --assets "$RETRO_ROOT/assets" --rescorer "$RETRO_ROOT/edison.py" \
    --out "$RETRO_ROOT/edison-final" --workers 4
```

These commands evaluate the default planner and **Edison’s final published program**. The latter serves as a final-performance reference. For a matched-budget comparison, use Edison’s Phase 1 trajectory at candidate 100 in Figure 1 and label any value read from the figure as approximate. The published 91% figure uses a separate 10,000-target held-out evaluation with a different search budget. This trial reports training-panel performance.

The target IDs, tiers, heavy-atom counts and SMILES come from Appendix A. The optional extractor verifies the dated report and the reconstructed 1,070-line listing in Appendix D by SHA-256. AiZynthFinder 4.4.1 is pinned here. Search randomness uses a fixed per-target seed shared by every candidate. The paper’s default result of 5/72 is a calibration reference. [Edison technical report](https://advances.edisonscientific.com/papers/stock-aware-retrosynthesis.pdf) · [AiZynthFinder](https://github.com/MolecularAI/aizynthfinder)

## The agent harness

`agent_campaign.py` runs the same search with the skill campaign's structure instead of one
API call per block. Each call is a fresh `claude -p` (default `claude-opus-5-5`, extra-high
effort) in the sandbox of `aobench.agent`, working in a workspace that holds
[METHOD.md](METHOD.md), [PROBLEM.md](PROBLEM.md), `data.csv`, per-target `results/`, an
append-only `decisions.md` and its own `agent/context.md`. It proposes a program in `work/`
with listed settings or an optimizer, checks the proposal with `validate.py`, and the harness
commits and measures it through `run_candidate.py`. `campaign.py` stays as the record of the
earlier campaigns. Run it with the root project's environment; this project's `.venv` runs
the evaluator:

```bash
cd benchmark/retrosynthesis
uv run --project ../.. python -m unittest -q test_agent_campaign
uv run --project ../.. python agent_campaign.py --out ../runs/retrosynthesis/<run> \
    --assets ../runs/retrosynthesis/assets --memory-per-worker-gb 3
```

With `--remote-host` the measurements go to a Slurm cluster through [run.slurm](run.slurm)
instead, one whole node per candidate and one array job per listed block, while the agent keeps
running on this machine: the compute nodes have no internet, so the model calls cannot happen
there. An optimizer block stays serial, because `suggest()` needs the previous result. The block
carries its own `targets.csv` and `trial.json`, so the panel is this campaign's, not the remote
checkout's. The alias needs a live ControlMaster on the machine running the harness, and the
cluster needs this project's `.venv` and the staged assets:

```bash
uv run --project ../.. python agent_campaign.py --out ../runs/retrosynthesis/<run> \
    --remote-host trillium --remote-root /scratch/bhanum1/retro-campaign \
    --account ctb-moosavi5 --walltime 00:30:00
```

## Exploratory analysis

`analysis/` is scratch work kept for reference, not a paper figure. `overlay.py` draws a
finished campaign's trajectory over the AlphaEvolve and AGAE mean curves of the report's
Figure 1, digitised into `edison_curves.json`. Values read from a figure are approximate.
Run it from the repository root, which has `phdstyle`:

```bash
.venv/bin/python benchmark/retrosynthesis/analysis/overlay.py
```

## The held-out panel

`heldout_targets.csv` is 1,000 of the 10,000 PaRoutes n=5 v2 targets, the set the Edison
report generalizes to. The source list is `targets_n5.txt` of Zenodo record 7341155
(`sha256 dd5d37e6…`), and the draw is seed 0 of `prepare_heldout.py`, whose IDs carry the
0-based line index so the panel rebuilds from the source list alone. The stock and models
are the training ones: the report's held-out runs use the same public ZINC stock and
generic USPTO policy.

`heldout_trial.json` keeps the training search budget (100 MCTS iterations, 600 s cap, six
steps), so the comparison is at matched iterations rather than matched wall-clock. The
programs are frozen before they see this panel and nothing is tuned on it.

A panel is spent once a program has been scored on it: the number it gave then informs what
is built or chosen next, so a second program measured there is no longer held out. `--exclude`
draws a disjoint panel from the same 10,000 targets, one per evaluation. Chain every panel
already used; the IDs carry the source line, so disjointness is checkable from the CSVs alone.

```bash
.venv/bin/python prepare_heldout.py <targets_n5.txt> heldout_targets.csv --count 1000
.venv/bin/python prepare_heldout.py <targets_n5.txt> heldout_targets_2.csv \
    --exclude heldout_targets.csv --count 1000
.venv/bin/python evaluate.py --assets "$RETRO_ROOT/assets" --targets heldout_targets.csv \
    --trial heldout_trial.json --out "$RETRO_ROOT/heldout/default" --workers 5
```

Add `--rescorer` and `--settings` for a candidate, or `--rescorer "$RETRO_ROOT/edison.py"`
for Edison's published Phase 3 program (Appendix D, Listing 1).

The results of that comparison are in [analysis/heldout/RESULTS.md](analysis/heldout/RESULTS.md),
with each arm's `summary.json` and the `config.json` that records the target, candidate and
evaluator hashes. The per-target outputs stay in `$RETRO_ROOT/heldout/` and are not committed.

## The PubChem panel

A second, harder held-out panel comes from a PubChem compound export rather than from
PaRoutes: it is a distribution the rescorer was never evolved against, so it tests
generalization rather than the matched comparison. The export carries InChI, not SMILES,
and includes salts, mixtures and formulations, so `prepare_pubchem.py` keeps only the
single-component compounds that round-trip InChI to SMILES and back at the same
heavy-atom count, and drops the rest rather than stripping or repairing them. The CID
becomes the panel id, so every target traces back to one PubChem row.

96,494 of the exported 105,000 survive (53 unparsable, 8,453 multi-component, no duplicate
structures), with 63% in the 20-40 heavy atom band of the training panel, a median of 24
and a long tail to 485. `pubchem_trial.json` keeps the training search budget, as the
PaRoutes panel does, so the comparison is at matched iterations.

One node cannot hold 96,494 searches inside a sensible wall time, so `--shards` also writes
the panel as numbered contiguous slices that concatenate back to it. Each shard is a panel
in its own right and is evaluated as its own case: `run.slurm` prefers a `targets.csv`
inside the case to the block's own, so an array of 97 cases, each holding one shard, runs
the whole panel for one program.

```bash
.venv/bin/python prepare_pubchem.py <export.csv> "$RETRO_ROOT/pubchem/pubchem_targets.csv" --shards 97
```

Neither the panel nor its shards are committed: they are 16 MB of derived data that
`prepare_pubchem.py` rebuilds from the export (`sha256 d90ed3bb…`) deterministically.
