"""Uniform random selection from a finite pool, without replacement.

The pure-luck reference for a pool task, and the counterpart of `sobol` for one: every row not yet
proposed is equally likely, so the expected number of picks to reach one of K target rows in a pool
of N is (N + 1) / (K + 1). A continuous random search is **not** this. Its uniform points favour
rows with empty space around them, and in a high-dimensional pool that is a handful of extreme rows
(on the grey-box pool `mat_1`, 5000 uniform points reach 18 of 9525 rows).

This optimizer MINIMIZES, and ignores the values when choosing.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from . import OptimizerExhausted


class PoolRandomSearch:
    """A seeded permutation of the pool: `ask_pool` takes its first still-available row.

    Parameters
    ----------
    candidates : array-like of shape (n, d)
    seed : int, optional
    """

    def __init__(self, candidates, seed: Optional[int] = None, bounds=None, n_init: int = 0):
        self.candidates = np.asarray(candidates, dtype=float)
        if self.candidates.ndim != 2 or not self.candidates.size:
            raise ValueError("candidates must be a nonempty (n, d) matrix")
        self.dim = self.candidates.shape[1]
        self.n_init = n_init
        self.rng = np.random.default_rng(seed)
        self._order = self.rng.permutation(len(self.candidates))
        self.X_ = np.empty((0, self.dim))
        self.y_ = np.empty((0,))

    def ask_pool(self, available_indices) -> int:
        idx = np.asarray(available_indices)
        if not len(idx):
            raise OptimizerExhausted("no unevaluated candidate rows remain")
        return int(self._order[np.isin(self._order, idx)][0])

    def tell(self, X, y) -> None:
        self.X_ = np.vstack([self.X_, np.atleast_2d(np.asarray(X, dtype=float))])
        self.y_ = np.concatenate([self.y_, np.atleast_1d(np.asarray(y, dtype=float))])

    def best(self):
        if len(self.y_) == 0:
            raise RuntimeError("No evaluations recorded yet; call tell() first.")
        i = np.argmin(self.y_)
        return self.X_[i], self.y_[i]
