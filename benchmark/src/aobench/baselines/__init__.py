"""The baseline optimizers, and `make_solver` to build one by name.

Every baseline minimizes over a box and speaks the same ask/tell interface:

    opt = make_solver(name, bounds, seed, budget, noisy)
    X = opt.ask(1)          # a (1, d) array
    opt.tell(X, y)          # y: array of one observed value

Seven are single methods; six select or switch among methods: `shiwa` and `ngopt` pick from the
task's features (NGOpt may chain several in a run), `bandit` by UCB, `rldas` by a policy trained
with reinforcement learning on other functions, and `hcma` and `trego` switch during the run by
fixed rules. A solver
that has nothing more to propose raises OptimizerExhausted from `ask`.
"""
from __future__ import annotations


class OptimizerExhausted(Exception):
    """Raised by `ask` when the optimizer has nothing more to propose (a local solver that converged).
    Restarting catches it and starts again; the runner stops the campaign if it escapes."""


SINGLE = ["sobol", "lbfgsb", "cobyla", "bobyqa", "cma_es", "smac", "gpbo"]
# Solvers for a finite pool. They speak a different interface -- `ask_pool(available_indices)`
# returns the index of a row, and `tell` takes that row and its value -- because a pool task must
# not be solved by optimizing over a box and snapping the result to the nearest row; see
# baselines/pool_random.py. This is the protocol the grey-box comparisons use.
POOL = ["pool_random", "pool_gp_bo"]
SELECTORS = ["shiwa", "ngopt", "bandit", "rldas", "hcma", "trego"]  # hcma, trego: rule-based switchers  # reported, but never set the "best" that soft fails are measured from
SOLVERS = SINGLE + SELECTORS
SLOW = {"gpbo", "smac", "bandit", "rldas", "trego"}  # scheduled first, and logged one by one


def make_solver(name: str, bounds, seed: int, budget: int, noisy: bool = False):
    # Imported lazily: torch (GP-BO), SMAC and nevergrad (Shiwa) are slow to import.
    if name == "sobol":
        from .sobol import SobolSearch
        return SobolSearch(bounds, seed=seed)
    if name == "gpbo":
        from .gpbo import GPBO
        return GPBO(bounds, seed=seed)
    if name == "smac":
        from .smac import SMAC
        return SMAC(bounds, seed=seed, budget=budget)
    if name == "shiwa":
        from .shiwa import Shiwa
        return Shiwa(bounds, seed=seed, budget=budget, noisy=noisy)
    if name == "ngopt":
        from .shiwa import Shiwa
        return Shiwa(bounds, seed=seed, budget=budget, noisy=noisy, selector="NGOpt")
    if name == "trego":
        from .trego import TREGO
        return TREGO(bounds, seed=seed)
    if name == "hcma":
        from .hcma import HCMA
        return HCMA(bounds, seed=seed)
    if name == "rldas":
        from .rldas import RLDAS
        return RLDAS(bounds, lambda arm: make_solver(arm, bounds, seed, budget, noisy), seed=seed, budget=budget,
                     noisy=noisy)
    if name == "bandit":
        from .bandit import Bandit
        return Bandit(bounds, lambda arm: make_solver(arm, bounds, seed, budget, noisy), seed=seed, budget=budget)
    # The local solvers restart from a random point whenever they stop, so they use the whole budget.
    from .restarts import Restarting
    if name == "lbfgsb":
        from .lbfgsb import LBFGSB
        return Restarting(LBFGSB, bounds, seed)
    if name == "cobyla":
        from .cobyla import COBYLA
        return Restarting(COBYLA, bounds, seed)
    if name == "bobyqa":
        from .bobyqa import BOBYQA
        return Restarting(BOBYQA, bounds, seed)
    if name == "cma_es":
        from .cma_es import CMAES
        return Restarting(CMAES, bounds, seed, stop_when_converged=True)
    raise ValueError(f"unknown solver {name!r}; choose from {SOLVERS}")


def make_pool_solver(name: str, candidates, seed: int, n_init: int = 10):
    """Build a pool solver by name: `opt.ask_pool(available) -> row index`, then `opt.tell(row, y)`."""
    if name == "pool_random":
        from .pool_random import PoolRandomSearch
        return PoolRandomSearch(candidates, seed=seed, n_init=n_init)
    if name == "pool_gp_bo":
        from .gpbo import GPBO
        return GPBO(seed=seed, candidates=candidates, n_init=n_init)
    raise ValueError(f"unknown pool solver {name!r}; known: {POOL}")
