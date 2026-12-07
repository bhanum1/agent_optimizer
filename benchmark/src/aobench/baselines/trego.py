"""TREGO (Diouane, Picheny, Le Riche and Scotto Di Perrotolo, J. Global Optimization 86, 2023):
EGO with a trust region, switching between global and local EI steps by fixed rules.

The rules, with the paper's defaults (the search runs in the unit cube):
- Initial design: 2 * dim + 4 points, a maximin Latin hypercube (the best of 50 random ones).
- A cycle starts with G = 1 global step: the maximizer of EI over the whole box. It is a success if
  it improves the best value by at least rho(sigma) = sigma ** 2; then sigma <- sigma / beta and the
  next cycle starts.
- After a failed global step come up to L = 4 local steps (the paper's gl1-4 variant, the one it
  recommends): the maximizer of EI in the box of half-width sigma around the best point, clipped
  to the unit cube. The first successful local step ends the local phase and sigma <- sigma / beta;
  if none succeeds, sigma <- beta * sigma. Then back to a global step.
- beta = 0.9, sigma0 = 0.5 * (1/5) ** (1/dim), so the first trust region is a fifth of the volume.

The model is one GP over every point, as in the paper: Matern 5/2 with one length scale per
dimension, constant mean, hyperparameters refit by marginal likelihood before every step. Two
departures, both standard in BoTorch: EI is maximized as LogEI (the same maximizer, better
numerically), and the GP learns a noise term, since some tasks are noisy (TREGO itself assumes no
noise). The paper's d_min (a tiny hole around the best point) is left out.

This optimizer MINIMIZES.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import torch
from scipy.spatial.distance import pdist
from scipy.stats import qmc

warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
warnings.filterwarnings("ignore", message=".*Optimization failed.*")

from botorch.acquisition.analytic import LogExpectedImprovement  # noqa: E402
from botorch.fit import fit_gpytorch_mll  # noqa: E402
from botorch.models import SingleTaskGP  # noqa: E402
from botorch.models.transforms.input import Normalize  # noqa: E402
from botorch.models.transforms.outcome import Standardize  # noqa: E402
from botorch.optim import optimize_acqf  # noqa: E402
from gpytorch.kernels import MaternKernel, ScaleKernel  # noqa: E402
from gpytorch.mlls import ExactMarginalLogLikelihood  # noqa: E402

BETA = 0.9
G, L = 1, 4


class TREGO:
    def __init__(self, bounds, seed: Optional[int] = None):
        self.bounds = np.asarray(bounds, dtype=float)
        self.dim = d = self.bounds.shape[0]
        self.seed = 0 if seed is None else int(seed)
        self._lower, self._span = self.bounds[:, 0], self.bounds[:, 1] - self.bounds[:, 0]
        designs = [qmc.LatinHypercube(d, seed=np.random.default_rng([self.seed, k])).random(2 * d + 4)
                   for k in range(50)]
        self._init = list(max(designs, key=lambda D: pdist(D).min()))
        self.sigma = 0.5 * 0.2 ** (1 / d)
        self.phase, self.local_left = "global", 0
        self._pending = None  # (phase, best value before the step)
        self._n_asked = 0
        self.X_ = np.empty((0, d))
        self.y_ = np.empty((0,))
        self.log = []  # (evaluation, phase, success, sigma after), one per step after the design

    def ask(self, n: int = 1) -> np.ndarray:
        return np.array([self._next() for _ in range(n)])

    def _next(self) -> np.ndarray:
        self._n_asked += 1
        if self._init:
            return self._lower + self._init.pop(0) * self._span
        torch.manual_seed(self.seed * 100003 + self._n_asked)
        U = (self.X_ - self._lower) / self._span
        X = torch.tensor(U, dtype=torch.double)
        Y = torch.tensor(self.y_, dtype=torch.double).unsqueeze(-1)
        unit = torch.stack([torch.zeros(self.dim), torch.ones(self.dim)]).double()
        model = SingleTaskGP(X, Y, covar_module=ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=self.dim)),
                             input_transform=Normalize(d=self.dim, bounds=unit), outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        acq = LogExpectedImprovement(model, best_f=Y.min(), maximize=False)
        if self.phase == "global":
            box = unit
        else:
            c = U[np.argmin(self.y_)]
            box = torch.tensor(np.stack([np.clip(c - self.sigma, 0, 1), np.clip(c + self.sigma, 0, 1)]))
        cand, _ = optimize_acqf(acq, bounds=box, q=1, num_restarts=10, raw_samples=512)
        self._pending = (self.phase, float(self.y_.min()))
        return self._lower + cand.detach().numpy()[0] * self._span

    def tell(self, X, y) -> None:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        self.X_ = np.vstack([self.X_, X])
        self.y_ = np.concatenate([self.y_, y])
        if self._pending is None:
            return
        phase, best = self._pending
        self._pending = None
        success = float(y.min()) <= best - self.sigma ** 2
        if phase == "global":
            if success:
                self.sigma /= BETA
            else:
                self.phase, self.local_left = "local", L
        else:
            self.local_left -= 1
            if success:
                self.sigma /= BETA
                self.phase = "global"
            elif self.local_left == 0:
                self.sigma *= BETA
                self.phase = "global"
        self.log.append((len(self.y_), phase, success, self.sigma))

    def best(self):
        i = np.argmin(self.y_)
        return self.X_[i], self.y_[i]
