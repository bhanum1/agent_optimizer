"""Nevergrad's rule-based selectors, Shiwa (Liu et al., GECCO 2020) and its successor NGOpt
(Meunier et al., IEEE TEVC 2022, Nevergrad's default), using the baseline ask/tell interface.

Uses the installed, version-pinned implementation, not a reimplementation of
the paper's decision tree. The budget, noise flag and sequential worker count
are supplied before selection. No task identity or noise-free values are used.

Nevergrad's bounded Array defaults set the initial point to the box midpoint
and mutation scales to one sixth of each range. Internal optimizer settings
are otherwise unchanged. On noisy continuous tasks Shiwa selects TBPSA.
Scoring uses the best observed point, as for every other baseline here,
rather than Nevergrad's potentially different final recommendation.

One fix to Nevergrad 1.0.12: its MetaModel (NGOpt's choice on noise-free tasks) calls float() on a
one-element array, which numpy 2.4 refuses (older numpy only warned). `float` in that module is
replaced by one that takes the element first, as older numpy did; nothing else changes.

Two more, so that a campaign can be run again with the same result and its process can exit:
- MetaModel's CMA-ES is pycma's fmin (Nevergrad's CmaFmin2), called without a seed, so pycma seeds
  itself from the clock. Each call now gets a seed from the campaign's seed and the call's number.
- That CMA-ES runs in a thread, which keeps sampling from numpy's global generator after each tell
  while the main thread fits the surrogate, which also draws from it (Nevergrad seeds the Powell
  and DE it minimizes the surrogate with from it). Which draws first depended on timing. Each fit
  now waits until the optimizer threads have posted their next point.
- Nevergrad stops those threads only when their optimizer is garbage-collected, which never happens
  before the interpreter waits for its threads at exit: a finished campaign's process hangs.
  `close()` stops them; the runners call it at the end of each campaign.

NGOpt's plan can switch during a run, and `switches` records each switch (for aobench.ngopt_cf):
- "chain": a Chaining plan (NGOpt's on noisy tasks: a portfolio for half the budget, then a noisy
  (1+1)) moves to its next optimizer. keep="chain" stays with the first one to the end.
- "metamodel": MetaModel (its choice on noise-free tasks) first uses its quadratic surrogate's
  optimum in place of CMA-ES's point, once it has enough points; then every so often. keep=
  "metamodel" never uses the surrogate: a fit that succeeds is refused, so CMA-ES asks instead
  (MetaModel's own fallback when a fit fails). Fits run as in the original, so that the run is the
  same up to the switch.
"""

from __future__ import annotations

from collections import deque
from importlib.metadata import version

import numpy as np


class Shiwa:
    """Sequential Shiwa with seeded candidates and observed-value history."""

    def __init__(self, bounds, seed=None, budget=100, noisy=False, selector="Shiwa", keep=None):
        import nevergrad as ng  # Optional evaluator backend; never in agent runtime.
        import nevergrad.optimization.metamodel as metamodel
        import nevergrad.optimization.optimizerlib as optimizerlib
        import cma

        global _ACTIVE
        metamodel.float = _scalar  # see the module docstring
        if not getattr(optimizerlib.learn_on_k_best, "aobench", False):
            optimizerlib.learn_on_k_best = _learn_hook(optimizerlib.learn_on_k_best, metamodel.MetaModelFailure)
        if not getattr(cma.fmin, "aobench", False):
            cma.fmin = _seeded_fmin(cma.fmin)
        _ACTIVE = self
        self.seed = 0 if seed is None else int(seed)
        self._fmin_calls = 0
        assert keep in (None, "chain", "metamodel")
        self.keep = keep
        self.switches = []  # dict(after=evaluations so far, kind)
        self._chain_seen = False

        self.bounds = np.asarray(bounds, dtype=float)
        if (self.bounds.ndim != 2 or self.bounds.shape[1] != 2
                or not len(self.bounds) or not np.isfinite(self.bounds).all()
                or not (self.bounds[:, 0] < self.bounds[:, 1]).all()):
            raise ValueError("bounds must contain finite [low, high] pairs with low < high")
        self.dim = len(self.bounds)
        self.noisy = bool(noisy)
        parameter = ng.p.Array(shape=(self.dim,), lower=self.bounds[:, 0], upper=self.bounds[:, 1])
        parameter.function.deterministic = not self.noisy
        if seed is not None:
            parameter.random_state.seed(seed)
        self.selector = selector
        self._shiwa = ng.optimizers.registry[selector](parametrization=parameter, budget=budget, num_workers=1)
        self._pending = deque()
        self.X_ = np.empty((0, self.dim))
        self.y_ = np.empty(0)

    def ask(self, n=1):
        """Request one point; tell its observation before requesting another."""
        if n != 1 or self._pending:
            raise ValueError(f"{self.selector} requires sequential ask(1), tell calls")
        if not self._chain_seen and len(self.y_):
            self._find_chain()
        candidate = self._shiwa.ask()
        self._pending.append(candidate)
        return np.asarray(candidate.value, dtype=float).reshape(1, self.dim).copy()

    def tell(self, X, y):
        """Report an observation for the exact Nevergrad candidate just asked."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        if (not self._pending or X.shape != (1, self.dim) or y.shape != (1,)
                or not np.isfinite(y).all()
                or not np.array_equal(X[0], self._pending[0].value)):
            raise ValueError("tell must supply the pending point and one finite observation")
        self._shiwa.tell(self._pending[0], float(y[0]))
        self._pending.popleft()
        self.X_ = np.vstack([self.X_, X])
        self.y_ = np.concatenate([self.y_, y])

    def _find_chain(self):
        """After the first evaluation (when NGOpt has built its choice): note a Chaining plan's switch,
        or in its counterfactual remove it."""
        self._chain_seen = True
        opt = self._shiwa
        while hasattr(opt, "optim"):
            opt = opt.optim
        if type(opt).__name__ != "_Chain" or len(opt.optimizers) != 2:
            return
        first = opt.optimizers[0]
        if self.keep == "chain":
            first.budget = None  # the chain then never moves on; nothing before the switch changes
        elif first.budget < self._shiwa.budget:
            self.switches.append(dict(after=int(first.budget), kind="chain"))

    def close(self):
        """Stop the threads Nevergrad runs optimizers in (see the module docstring)."""
        global _ACTIVE
        for t in _recast_threads():
            t.stop()
        if _ACTIVE is self:
            _ACTIVE = None

    def best(self):
        """Best evaluated point by observed value, matching other baselines."""
        if not len(self.y_):
            raise RuntimeError("No evaluations recorded yet; call tell() first.")
        i = int(np.argmin(self.y_))
        return self.X_[i], self.y_[i]

    def metadata(self):
        return {"nevergrad_version": version("nevergrad"),
                "selector": self.selector, "selected_optimizer": _chosen(self._shiwa),
                "noisy": self.noisy, "num_workers": 1,
                "parameterization": "bounded Array defaults (midpoint, range/6 scale)",
                "scoring": "best observed point"}


def _chosen(opt) -> str:
    """The optimizer a selector chose, following nested selectors (NGOpt delegates to others)."""
    names = []
    while hasattr(opt, "optim"):
        opt = opt.optim
        names.append(opt.name)
    return " > ".join(names) or opt.name


def _scalar(x) -> float:
    """float() of a number or a one-element array, as numpy before 2.4 allowed."""
    return float(np.asarray(x).item())


_ACTIVE = None  # the campaign in this process (one at a time)


def _learn_hook(learn, failure):
    """MetaModel's surrogate fit, noting its first use, or refusing it in the counterfactual."""
    def hooked(*args, **kwargs):
        me = _ACTIVE
        _wait_idle()
        data = learn(*args, **kwargs)
        if me is not None and me.keep == "metamodel":
            raise failure("aobench: the counterfactual without the surrogate")
        if me is not None and not any(s["kind"] == "metamodel" for s in me.switches):
            me.switches.append(dict(after=len(me.y_), kind="metamodel"))
        return data
    hooked.aobench = True
    return hooked


def _seeded_fmin(fmin):
    """pycma's fmin with a seed from the campaign (see the module docstring)."""
    def seeded(*args, options=None, **kwargs):
        me = _ACTIVE
        options = dict(options or {})
        if me is not None and "seed" not in options:
            me._fmin_calls += 1
            options["seed"] = 1 + (me.seed * 1000 + me._fmin_calls) % (2 ** 31 - 2)
        return fmin(*args, options=options, **kwargs)
    seeded.aobench = True
    return seeded


def _recast_threads():
    """The live threads Nevergrad runs recast optimizers (pycma, scipy) in."""
    import threading

    from nevergrad.optimization.recaster import _MessagingThread
    return [t for t in threading.enumerate() if isinstance(t, _MessagingThread) and t.is_alive()]


def _wait_idle(timeout=60.0):
    """Wait until every recast optimizer thread has posted its next point (or ended), so that it is not
    drawing random numbers while the main thread does (see the module docstring)."""
    import time

    end = time.monotonic() + timeout
    while any(t.is_alive() and t.messages_ask.empty() for t in _recast_threads()):
        if time.monotonic() > end:
            raise RuntimeError("aobench: a Nevergrad optimizer thread did not post its point")
        time.sleep(0.0005)
