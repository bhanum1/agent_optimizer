"""HCMA (Loshchilov, Schoenauer and Sebag, GECCO 2013 BBOB workshop): a hybrid that switches
between a quadratic-model local solver, coordinate-wise line searches and surrogate-assisted
BIPOP-CMA-ES by fixed rules. The paper's settings, in the unit cube:

1. NEWUOA for the first 10 * dim evaluations (2 * dim + 1 interpolation points), from a uniform
   random point. Here Powell's BOBYQA, NEWUOA's version for a box (Py-BOBYQA, Cartis et al.
   2019), with the largest starting radius the box allows (the paper's is 10 on BBOB's [-5, 5]).
2. Then BIPOP-aCMA-ES with a surrogate, and parallel STEP beside it on half of the evaluations:
   - STEP (Swarzberg et al. 1994) searches every coordinate at once from the best point so far:
     each iteration one evaluation per coordinate, at the middle of the interval that most easily
     holds a value below the line's best by l = 1e-10 (the least curvature a parabola through its
     two ends needs to reach it), then one evaluation of the point that combines every coordinate's
     best. After nMinIterSTEP = 10 iterations, STEP stops for good when its best is worse than
     CMA-ES's, or the combined point is worse than the previous one by more than p = 1e-8 (the
     function is then not separable, or noisy).
   - CMA-ES restarts in the BIPOP scheme (Hansen 2009): each restart goes to whichever of the two
     regimes has used fewer evaluations, the large one doubling the population, the small one a
     random smaller population and step size. Active covariance update, sigma0 = 0.2 of the box.
3. Points from NEWUOA and STEP are not used by the surrogate.

One departure: the paper's surrogate is a ranking SVM with self-adapted hyperparameters
(s*ACM-ES-k), whose code is no longer online. This uses pycma's lq-CMA-ES surrogate (Hansen 2019,
a linear-quadratic model, the surrogate pycma ships) in its place. kλ = 1, the paper's value
below 10 dimensions, so the surrogate's population is CMA-ES's own.

The algorithm is closed-loop, so it runs in a background thread whose objective posts each point
to a queue and blocks until the value comes back. It never stops by itself: BIPOP restarts until
the campaign's budget is spent.

This optimizer MINIMIZES.
"""
from __future__ import annotations

import math
import queue
import threading
import warnings
from typing import Optional

import numpy as np

warnings.filterwarnings("ignore", message="Could not import matplotlib.*")
import cma  # noqa: E402
import cma.fitness_models as fm  # noqa: E402
import pybobyqa  # noqa: E402

L_TOL, P_TOL, MIN_ITER = 1e-10, 1e-8, 10
SIGMA0 = 0.2


class _Stop(Exception):
    """Raised inside the thread when the campaign is over (never in practice: the thread is a daemon)."""


class HCMA:
    def __init__(self, bounds, seed: Optional[int] = None, keep: Optional[str] = None):
        """keep: a counterfactual for aobench.hcma_cf, the method a rule switched away from kept on
        to the end of the budget. "newuoa": BOBYQA runs past 10 n evaluations, restarting from a
        uniform random point whenever it stops. "step": STEP is never stopped."""
        assert keep in (None, "newuoa", "step")
        self.keep = keep
        self.bounds = np.asarray(bounds, dtype=float)
        self.dim = self.bounds.shape[0]
        self.seed = 0 if seed is None else int(seed)
        self._lower, self._span = self.bounds[:, 0], self.bounds[:, 1] - self.bounds[:, 0]
        self._rng = np.random.default_rng([self.seed, 2013])
        self._ask_q: queue.Queue = queue.Queue()
        self._tell_q: queue.Queue = queue.Queue()
        self.X_ = np.empty((0, self.dim))
        self.y_ = np.empty((0,))
        self.phase = "newuoa"
        self.log = []  # (evaluation, event) for every phase change
        self.switches = []  # the rules' switches: dict(after=evaluations so far, kind, forced)
        self.error = None
        self._thread = threading.Thread(target=self._main, daemon=True)
        self._thread.start()

    # --- ask/tell, from the main thread -------------------------------------------------------
    def ask(self, n: int = 1) -> np.ndarray:
        if n != 1:
            raise NotImplementedError("HCMA proposes one point at a time")
        u = self._ask_q.get()
        if u is None:
            raise RuntimeError(f"HCMA's thread failed: {self.error!r}")
        return (self._lower + u * self._span).reshape(1, -1)

    def tell(self, X, y) -> None:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        self.X_ = np.vstack([self.X_, X])
        self.y_ = np.concatenate([self.y_, y])
        self._tell_q.put(float(y[0]))

    def best(self):
        i = np.argmin(self.y_)
        return self.X_[i], self.y_[i]

    # --- the algorithm, in its own thread -----------------------------------------------------
    def _f(self, u) -> float:
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        self._ask_q.put(u)
        y = self._tell_q.get()
        if self._best is None or y < self._best[1]:
            self._best = (u.copy(), y)
        return y

    def _event(self, what: str):
        self.log.append((len(self.y_), what))

    def _main(self):
        try:
            self._best = None
            self._run()
        except Exception as e:  # noqa: BLE001  surfaced by the next ask
            self.error = e
            self._ask_q.put(None)

    def _run(self):
        n = self.dim
        # 1. NEWUOA (BOBYQA) for 10 n evaluations.
        count = [0]

        cap = 10 * n

        def f_newuoa(u):
            if self.keep != "newuoa" and count[0] >= cap:  # BOBYQA may finish its last step; cut it at 10 n
                raise _Budget
            count[0] += 1
            return self._f(u)

        def bobyqa(x0):
            try:
                pybobyqa.solve(f_newuoa, x0, bounds=(np.zeros(n), np.ones(n)), npt=2 * n + 1, rhobeg=0.5,
                               rhoend=1e-12, maxfun=cap if self.keep != "newuoa" else 10 ** 5, do_logging=False)
            except _Budget:
                pass

        bobyqa(self._rng.uniform(0, 1, n))
        if self.keep == "newuoa":  # the counterfactual: BOBYQA, restarted, to the end of the budget
            while True:
                bobyqa(self._rng.uniform(0, 1, n))
        # Forced if BOBYQA had stopped by itself before 10 n: then there was no choice.
        self.switches.append(dict(after=len(self.y_), kind="newuoa", forced=count[0] < cap))
        self._event(f"newuoa done after {count[0]}")

        # 2. BIPOP-aCMA-ES with surrogate, and parallel STEP while it lasts.
        self.phase = "cma+step"
        self._step = _STEP(self, self._best[0])
        self._cma_evals, self._cma_best = 0, math.inf
        lam_def = 4 + int(3 * math.log(n))
        used = {"large": 0, "small": 0}
        i_large, first, k = 0, True, 0
        while True:
            if first:
                regime, lam, sig = "large", lam_def, SIGMA0
                first = False
            elif used["small"] < used["large"]:
                regime, u = "small", self._rng.uniform()
                lam = max(lam_def, int(lam_def * (0.5 * 2 ** i_large) ** (u ** 2)))
                sig = SIGMA0 * 10 ** (-2 * u)
            else:
                regime, i_large = "large", i_large + 1
                lam, sig = lam_def * 2 ** i_large, SIGMA0
            k += 1
            self._event(f"cma restart {k}: {regime}, popsize {lam}, sigma {sig:.3g}")
            before = self._cma_evals
            self._cma_run(lam, sig, seed=self.seed * 1000 + k)
            used[regime] += self._cma_evals - before

    def _cma_run(self, lam: int, sig: float, seed: int):
        n = self.dim

        def f_cma(u):
            self._cma_evals += 1
            y = self._f(u)
            self._cma_best = min(self._cma_best, y)
            return y

        es = cma.CMAEvolutionStrategy(self._rng.uniform(0, 1, n), sig, {
            "popsize": lam, "bounds": [0, 1], "CMA_active": True, "verbose": -9,
            "CMA_injections_threshold_keep_len": 1, "seed": seed % (2 ** 32 - 1) + 1,
        })
        surrogate = fm.SurrogatePopulation(f_cma)
        while not es.stop():
            while self._step.alive and self._step.evals < self._cma_evals:
                self._step.iterate()
                if not self._step.alive:
                    self.switches.append(dict(after=len(self.y_), kind="step", forced=False))
                    self._event(f"step stopped: {self._step.why}")
            X = es.ask()
            es.tell(X, surrogate(X))
            es.inject([surrogate.model.xopt])


class _Budget(Exception):
    pass


class _STEP:
    """Parallel STEP: one line search per coordinate through a fixed base point."""

    def __init__(self, h: HCMA, base):
        self.h, self.base = h, np.asarray(base, dtype=float)
        self.alive, self.evals, self.iters, self.why = True, 0, 0, ""
        self.lines = None  # per coordinate: sorted xs, their values
        self.prev = None  # value of the previous combined point

    def _eval(self, u) -> float:
        self.evals += 1
        y = self.h._f(u)
        self.best = min(getattr(self, "best", math.inf), y)
        return y

    def _point(self, i: int, x: float):
        u = self.base.copy()
        u[i] = x
        return u

    def iterate(self):
        n = self.h.dim
        if self.lines is None:  # start: both ends of every line (the base point is known)
            yb = self.h._best[1] if np.allclose(self.h._best[0], self.base) else self._eval(self.base)
            self.lines = []
            for i in range(n):
                xs = sorted({0.0, float(self.base[i]), 1.0})
                ys = [yb if x == self.base[i] else self._eval(self._point(i, x)) for x in xs]
                self.lines.append([xs, ys])
            return
        for i, (xs, ys) in enumerate(self.lines):
            target = min(ys) - L_TOL
            best_d, at = math.inf, None
            for j in range(len(xs) - 1):
                dx = xs[j + 1] - xs[j]
                if dx < 1e-12:
                    continue
                a, b = ys[j] - target, ys[j + 1] - target
                d = (a + b + 2 * math.sqrt(a * b)) / dx ** 2
                if d < best_d:
                    best_d, at = d, j
            if at is None:
                continue
            x = 0.5 * (xs[at] + xs[at + 1])
            xs.insert(at + 1, x)
            ys.insert(at + 1, self._eval(self._point(i, x)))
        combined = np.array([xs[int(np.argmin(ys))] for xs, ys in self.lines])
        yc = self._eval(combined)
        self.iters += 1
        if self.iters > MIN_ITER and self.h.keep != "step":
            if self.best > self.h._cma_best:
                self.alive, self.why = False, f"worse than CMA-ES after {self.iters} iterations"
            elif self.prev is not None and yc > self.prev + P_TOL:
                self.alive, self.why = False, f"combined point got worse after {self.iters} iterations"
        self.prev = yc
