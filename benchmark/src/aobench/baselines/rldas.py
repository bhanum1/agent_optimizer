"""RL-DAS: dynamic algorithm selection by a policy trained with reinforcement learning
(Guo, Ma, Ma et al., "Deep Reinforcement Learning for Dynamic Algorithm Selection: A
Proof-of-Principle Study on Differential Evolution", IEEE TSMC 2024), on our portfolio.

As in RL-DAS, the run is cut into fixed intervals. Before each interval a policy network picks
the algorithm for it from features of the run so far, and the algorithm carries on from where it
was paused (RL-DAS's warm start). The policy was trained with PPO on BBOB functions that none of
the benchmark's tasks use (aobench.rldas_train). Nothing about the test task is used but its
dimension, budget, noise flag and observed values.

Everything but the choice is the UCB1 bandit's (aobench.baselines.bandit): the same five arms
(CMA-ES, Sobol, COBYLA, L-BFGS-B, GP-BO), each told only its own observations; the same paid
initialization block per arm; the same blocks of 25 evaluations; the same per-block reward, used
here as a feature. So RL-DAS and the bandit differ only in how they choose the next block's arm.

Departures from the paper, which selects among three DE variants sharing one population:
- The portfolio is the bandit's, not DE variants, and the interval is 25 evaluations, not 2500.
- RL-DAS's features include probes that cost evaluations (sampled next generations, random walks
  it does not count against the budget). Here every feature is computed from the evaluations
  already made: fitness-distance correlation and the dispersion of the best points (both in the
  paper), progress, stagnation, and per arm its share, last and mean block reward, and recency
  (in place of the paper's per-algorithm move history).
- The policy is a plain MLP (the paper attends over per-algorithm features).
At test time the arm is sampled from the policy, as in the authors' code (MetaBox's RL-DAS samples
in its test rollouts too), with a generator seeded from the campaign's seed, so a campaign is the
same every time it is run with that seed.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import OptimizerExhausted
from .bandit import Bandit

POLICY = Path(os.environ.get("AOBENCH_RLDAS_POLICY", "benchmark/runs/rldas/policy.npz"))
N_ARMS = len(Bandit.arm_names)
N_GLOBAL, N_PER_ARM = 9, 6
N_FEATURES = N_GLOBAL + N_ARMS * N_PER_ARM


class Policy:
    """Masked softmax over arms from a tanh MLP; weights from aobench.rldas_train."""

    def __init__(self, weights: dict, rng=None):
        self.w = {k: np.asarray(v, dtype=float) for k, v in weights.items()}
        self.rng = rng  # a Generator: sample (as RL-DAS does in training and test); None: most probable arm

    @classmethod
    def load(cls, path=POLICY):
        with np.load(path) as f:
            return cls({k: f[k] for k in f.files})

    def probs(self, x, mask):
        h = np.tanh(x @ self.w["W1"] + self.w["b1"])
        h = np.tanh(h @ self.w["W2"] + self.w["b2"])
        z = h @ self.w["W3"] + self.w["b3"]
        z = np.where(mask, z, -np.inf)
        p = np.exp(z - z[mask].max())
        return p / p.sum()

    def choose(self, x, mask):
        p = self.probs(x, mask)
        a = int(np.argmax(p)) if self.rng is None else int(self.rng.choice(len(p), p=p))
        return a, p, float(np.log(p[a]))


class RLDAS(Bandit):
    def __init__(self, bounds, make_arm, seed=None, budget=100, noisy=False, policy: Policy | None = None):
        super().__init__(bounds, make_arm, seed=seed, budget=budget)
        self.noisy = bool(noisy)
        if policy is None:
            policy = Policy.load()
            policy.rng = np.random.default_rng([0 if seed is None else int(seed), 7])  # sample, as the authors do
        self.policy = policy
        self.decisions = []  # one per policy choice: after, features, mask, action, logp

    def _select_arm(self):
        available = ~self.exhausted
        if not available.any():
            raise OptimizerExhausted("every RL-DAS arm is exhausted")
        unplayed = [a for a in np.flatnonzero(available) if not self.arm_values[a]]
        if unplayed:
            return int(unplayed[0]), None
        x = self.features()
        a, p, logp = self.policy.choose(x, available)
        self.decisions.append(dict(after=len(self.y_), features=x, mask=available.copy(), action=a, logp=logp))
        return a, [round(float(v), 4) for v in p]

    def _start_block(self):
        super()._start_block()
        self._active["policy_probs"] = self._active.pop("ucb_index")

    # ---- features -----------------------------------------------------------------------------
    def features(self) -> np.ndarray:
        y, n = self.y_, len(self.y_)
        ref = self._reference(y)
        n_init = sum(b["used"] for b in self.blocks if b["initialization"])
        chosen = [b for b in self.blocks if not b["initialization"]]

        def decades(before, after):
            return 3.0 if after - ref <= 0 else float(np.clip(np.log10((before - ref) / (after - ref)), 0, 3))

        best = float(y.min())
        recent = [b for b in chosen[-2:]]
        before_recent = float(y[:recent[0]["after"]].min()) if recent else float(y[:n_init].min())
        cummin = np.minimum.accumulate(y)
        improved = np.flatnonzero(np.diff(cummin) < 0)
        since = n - 1 - (improved[-1] + 1) if len(improved) else n
        g = [n / self.budget, np.log10(self.budget) / 4, self.dim / 10, float(self.noisy),
             decades(float(y[:n_init].min()), best) / 3, decades(before_recent, best) / 3,
             min(since / (4 * self.block_size), 1.0), *self._landscape()]
        last = self.blocks[-1]["arm"] if self.blocks else -1
        per = []
        for a in range(N_ARMS):
            played = [i for i, b in enumerate(chosen) if b["arm"] == a]
            r = self.rewards[a]
            per += [len(self.arm_values[a]) / max(n, 1), float(np.mean(r)) if r else 0.0, r[-1] if r else 0.0,
                    min((len(chosen) - played[-1]) / 10, 1.0) if played else 1.0, float(self.exhausted[a]),
                    float(a == last)]
        return np.array(g + per, dtype=float)

    def _landscape(self):
        """Fitness-distance correlation and the dispersion ratio of the best tenth (RL-DAS's fdc and
        disp_ratio), on the last 500 points, in the unit box."""
        X = (self.X_[-500:] - self.bounds[:, 0]) / (self.bounds[:, 1] - self.bounds[:, 0])
        y = self.y_[-500:]
        if len(y) < 10:
            return [0.0, 0.0]
        d = np.linalg.norm(X - X[np.argmin(y)], axis=1)
        r = np.argsort(np.argsort(y))
        fdc = float(np.corrcoef(d, r)[0, 1]) if d.std() > 0 else 0.0
        top = X[np.argsort(y)[:max(2, len(y) // 10)]]

        def spread(Z):
            return float(np.mean(np.linalg.norm(Z[:, None] - Z[None], axis=-1)))
        ratio = spread(top) / max(spread(X[:200]), 1e-12)
        return [fdc, min(ratio, 2.0) / 2]

    def metadata(self):
        m = super().metadata()
        m.update(selector="rl_das", policy=str(POLICY), choice="sampled from a PPO-trained policy (seeded)",
                 reward="(feature) bandit block reward")
        m.pop("exploration", None)
        return m
