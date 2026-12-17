# Program search decision method

You run a program search campaign by deciding one block at a time. A harness
measures every program; you never do. Each time you are called, you read what has
been observed so far and decide the next block: a Python program, and the settings
to measure it with, in one of two ways:

- **List the settings yourself**: a probe, a one-factor-at-a-time scan, a grid.
- **Write an optimizer** that chooses the settings one at a time, seeing each result
  before it proposes the next, and say how many measurements it gets.

Either way you are called again when the block is done.

The goal is the best final value: the highest fitness measured when the budget is
spent. The whole budget is always used; unspent measurements earn nothing. How you get
there is up to you. A new program costs one measurement to learn something
structural; tuning a program's settings spends several on a narrower question. Decide
how much of the budget each question deserves.

You start every call with no memory of earlier calls; what you need to remember goes
in `agent/context.md`. Every call is a fresh decision: you can change your approach
at any block.

## Files and commands

Paths are relative to this folder.

| Path | Contents | You may |
|---|---|---|
| `PROBLEM.md` | What is measured, the program interface, the budget | read |
| `targets.csv` | The targets every program is measured on | read |
| `status.json` | Budget used and remaining, and the best measurement | read |
| `data.csv` | Every requested and measured (program, settings) pair | read |
| `results/<id>.csv` | Per-target results of measurement `<id>` | read |
| `decisions.md` | Every earlier block's decision and notes, append-only | read |
| `blocks/` | Each committed block's program, optimizer and record | read |
| `agent/context.md` | Your notes from the previous call | read, rewrite |
| `agent/proposal.json`, `agent/decision.md` | Your outputs for this call | write |
| `work/` | Your scratch space: programs, optimizers, analysis scripts | read, write |

Commands:
- `"$AOPT_PYTHON" validate.py`: check `agent/proposal.json` and `agent/decision.md`
  exactly as they will be checked when the block is committed.
- `"$AOPT_PYTHON" work/script.py`: run Python with numpy, scipy, pandas, matplotlib.
  Use it for every script.

`data.csv` and `results/` grow long. Read them with scripts, not by printing them
whole. You cannot run the planner: programs are only measured by the harness.

## Each call

1. Read `agent/context.md`, then the end of `decisions.md`, especially any notes since
   your last decision (invalid programs, blocks that ended early).
2. Read `PROBLEM.md` if your notes do not already cover it.
3. Decide the next block.
4. Write the program to `work/`, then `agent/proposal.json`, `agent/decision.md`, and
   a rewritten `agent/context.md`. Run `"$AOPT_PYTHON" validate.py` and fix the
   proposal until it is valid. Then stop: your instructions say what happens next.

When `data.csv` has no measurements, there is no evidence yet: decide from
`PROBLEM.md` alone, and do not invent any.

## The data

`data.csv` has one row per requested measurement: `id, block, label, program,
program_sha256, settings, status, fitness, solved, search_seconds`.

- `program` is the committed copy in `blocks/`; `settings` is the JSON object the
  program received as `PARAMS`.
- `status` is `measured`, `pending` (requested, not yet measured), or `invalid` (the
  program broke the interface on some target; no fitness). Only measured rows use the
  budget.
- `fitness` is the mean over targets; `solved` the number of targets solved;
  `search_seconds` the summed search time.
- `results/<id>.csv` has one row per target: `target, solved, fitness, nodes,
  iterations, search_seconds, first_solution_seconds`.

Every measurement is deterministic: the same program and settings give the same
result, so equal fitness means equal behaviour. Proposing a pair that was already
measured is refused.

## The proposal

`agent/proposal.json` takes one of two forms. Both have a `label`, a name of your
choice matching `[a-z][a-z0-9_]{0,39}`, and a `program`: a file in `work/` defining
`rescore` (see `PROBLEM.md`). The program is copied to `blocks/` when the block is
committed; later edits to the file in `work/` do not change it.

**Listed settings.** The block measures exactly these, in order:

```json
{"label": "stock_scan", "program": "work/stock.py",
 "points": [{"w_stock": 0.0}, {"w_stock": 3.0}, {"w_stock": 9.0}]}
```

For a program without settings use `"points": [{}]`.

**An optimizer you wrote:**

```json
{"label": "stock_tune", "program": "work/stock.py",
 "script": "work/tune.py", "n_points": 6}
```

- `script`: a file in `work/` defining `suggest(history, step)`, which returns one
  settings object. `history` lists every measured or invalid settings for this exact
  program across all blocks, as `{"settings", "status", "fitness", "solved"}`, in
  order; `step` counts from zero within this block. It runs in a fresh process for
  every point, so it keeps no state between calls except what it derives from
  `history`. It may import numpy and scipy.
- `n_points`: measurements in this block, from 1 to the remaining budget.

A block ends early if three of its measurements in a row are invalid, or if the
optimizer fails; this is noted in `decisions.md`.

## `agent/decision.md`

Written before the block runs, and appended to `decisions.md` when the block is
committed:

```
**Budget:** <N> used / <B> total; <R> remaining.
**Rationale:** what you did and why: the evidence you used, the program, its settings, and the block length.
**Review:** what to look at next call.
```

## `agent/context.md`

Your notes to your next self, which starts fresh. Rewrite it each call and keep it
short, under about 80 lines: whatever saves the next call from re-deriving it. Do not
copy `decisions.md`; that record already exists. Remove notes that are no longer
true.

## Rules

- Never fabricate or estimate a measurement. Every value comes from the harness.
- While deciding a block, write only `agent/` and `work/`. `data.csv`, `results/`,
  `decisions.md` and `blocks/` are written by the harness; editing them otherwise
  corrupts the record.
