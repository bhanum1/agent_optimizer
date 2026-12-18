# Problem

Find a program that makes a fixed tree search solve as many targets as possible, as
cheaply as possible.

## What is measured

Each target is an independent AiZynthFinder Monte Carlo tree search, with the fixed USPTO
expansion and filter models and the ZINC stock of purchasable molecules. A target is
solved when the search finds a route whose leaves are all in stock. Each search has a
{iterations}-iteration limit, a {seconds}-second cap and at most {steps} expansion steps. Every
search uses a fixed per-target seed, shared by every measurement.

One measurement runs a program with one settings object on all {targets} targets in
`targets.csv`. Its fitness is the mean over targets of `1 + 1/(1 + tree_nodes)` on a
solved target and the best state score (between 0 and 1) on an unsolved one. Higher is
better: solving a target is worth more than any unsolved score, and a solved target
is worth more when the search tree stays small.

The budget is {budget} measured (program, settings) pairs. Invalid measurements do not
use it.

## What the program is for

The {targets} targets in `targets.csv` are a training sample, not the goal. The program
the campaign ends on is afterwards measured on a held-out panel of molecules it has never
seen, from a different source, and that measurement is the result. The goal is a program
that plans any molecule well.

Fitness on these targets is therefore a proxy for that, and a gain that does not come from
a rule about chemistry or about the search is not a gain. In particular, a program must
not recognise a target: nothing may key on a molecule's identity - its SMILES, its
formula, or any other label that names a molecule rather than describes it - and no
settings may be stored per target. A held-out molecule matches no such key, so a program
built that way is measured on the held-out panel as its fallback alone, and the campaign
ends with less than it started with.

Tuning against the measured targets is what the budget is for. Fitting them one at a time
is not.

## The program

The program replaces the search's expansion priors. It is a Python module defining

```python
def rescore(actions, priors, molecules):
    ...
    return scores
```

- `actions`: the candidate expansions the search is choosing between, AiZynthFinder
  `RetroReaction` objects with `.mol` (the molecule being expanded) and `.reactants`
  (a tuple of outcomes, each a tuple of the molecules it yields; empty when the
  template does not apply).
- `priors`: the expansion model's prior for each action, in the same order.
- `molecules`: the `TreeMolecule` objects being expanded.
- Return one finite nonnegative number per action, in order, with at least one
  positive when there are actions. They become the search's priors.

The program runs with two globals: `PARAMS`, the settings object of the measurement,
and `in_stock(molecule)`, which says whether a molecule is in the stock. Molecules
expose RDKit through `.rd_mol` and their SMILES through `.smiles`. Module state is
reset for every target and persists across calls within one target's search.

The identity program returns the priors unchanged:

```python
def rescore(actions, priors, molecules):
    return list(priors)
```

Work only through this interface: no file or network access, and no changes to the
planner. A program that raises, or returns an invalid list on any target, makes the
measurement invalid.
