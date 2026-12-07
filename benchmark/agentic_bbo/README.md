# AgenticBBO-Bench on our suite

Runs the agent and baselines of AgenticBBO-Bench (Chen et al. 2026,
[arXiv 2610.12183](https://arxiv.org/abs/2610.12183),
[lamda-bbo/agentic-bbo](https://github.com/lamda-bbo/agentic-bbo), MIT) on our six BBOB tasks.
This is a head-to-head comparison: their agent proposes every point itself, one model call per
evaluation, while ours writes an optimizer for each block.

Their code is not vendored. It is cloned into `external/agentic-bbo` (git-ignored) at commit
`a93ba3f` (12 Oct 2026) and runs in its own environment. This folder only adds our tasks to it.

## Setup

```bash
git clone https://github.com/lamda-bbo/agentic-bbo external/agentic-bbo
git -C external/agentic-bbo checkout a93ba3f
uv sync --project external/agentic-bbo --extra dev --extra bo
```

The agent also needs Docker, their agent image and the Codex CLI (see their README):

```bash
docker build -f external/agentic-bbo/docker/agent_process_control/Dockerfile -t agentic-bbo-frontier-agent:v2 external/agentic-bbo
```

## Run

Every command runs in their environment, with `benchmark/src` on the path (for
`aobench.tasks`) and `ioh` added:

```bash
export PYTHONPATH=$PWD/benchmark/src
alias abbo='uv run --offline --project external/agentic-bbo --with ioh==0.3.22 python benchmark/agentic_bbo/run.py'
abbo --list-tasks
abbo --task aobench_unstructured_2d --seed 0 --algorithm cma_es --output benchmark/runs/agentic_bbo_raw/unstructured_2d/cma_es/seed_0
abbo --task aobench_unstructured_2d --seed 0 --dry-run --output <dir>
abbo --task aobench_unstructured_2d --seed 0 --model-profile <profile.json> --output <dir>
abbo export <run dir> ... --out benchmark/runs/agentic_bbo --method agentic_bbo
```

Every option of their `python -m bbo.run` works (`--algorithm`, `--tools`,
`--model-profile`, `--resume`, `--dry-run`). Only the task names are ours: `aobench_<task>`
for each task in `aobench/tasks.py`. `--suite` defaults to `main` and `--seed` to 0.

`export` writes a finished run as `<out>/<task>/<method>/seed_<s>.csv` (`eval, y, regret`),
the same format as our harness and baselines. So `aobench.figures` and `aobench.fig2` can
draw it beside them. `regret` is recomputed from the configurations, noise-free, for the
best point observed so far.

## Protocol

| | Our harness | Theirs, on our tasks |
|---|---|---|
| Task | `aobench.tasks.BBOBTask`: same instance (seed + 1), same noise model | the same object, called by `suite.py` |
| Noise stream | sequential, replayed on resume | the same: on resume, `suite.py` replays the journal to bring the stream back in step |
| Initial data | none, and the agent spends the whole budget | their shared design: 2d scrambled-Sobol points (run seed), then budget − 2d new evaluations |
| Budget | our task's budget | the same total |
| What the agent sees | `x0`.., box [-5, 5], noisy or not, the budget | their anonymous BBOB text: the same facts, under an opaque task id |
| Model calls | one per block | one per evaluation (a persistent Codex session) |

The one difference is the shared initial design. Our agent spends those 2d evaluations
however it likes (most campaigns open with a Sobol or LHS design anyway).

## Cost

Their agent makes one round per new evaluation: 56 rounds on `unstructured_2d`, 280 on
`few_evals_10d`, and 1490 on each of the four tasks with a budget of 1500. Pilot on the two
small tasks before the large ones.
