"""Train RL-DAS's policy (aobench.baselines.rldas) with PPO on held-out BBOB functions.

    python -m aobench.rldas_train --out benchmark/runs/rldas --workers 22 --episodes 2000 --hours 20

Training problems: the BBOB functions none of the benchmark's tasks use. The tasks use f1 (sphere),
f7 (step ellipsoid), f10 (ellipsoid) and f21 (Gallagher 101 peaks); f2 (the separable ellipsoid)
and f22 (Gallagher 21 peaks) are their close relatives, so they are left out too. That leaves 18
functions. Instances 101 and up (the tasks use 1 to 10). Each episode draws a function, an instance
and one of the tasks' settings (dimension, budget, noise level), except the 60-evaluation one,
where the bandit's initialization takes the whole budget and there is nothing to choose.

An episode is one campaign. The policy samples an arm before each block; the reward of a choice is
the log10 regret it saves over its block, from the regret at the end of initialization, divided by
the budget: an episode's return is the area between the regret curve and that starting level,
the same area the decision analysis measures. Regret uses noise-free values, which training may
use; the policy itself sees only observed values.

PPO (Schulman et al. 2017) as in RL-DAS: actor and critic MLPs, clipped ratio 0.2, GAE (gamma 1,
lambda 0.95), entropy bonus. Episodes run in parallel worker processes, each with the policy as
it was when it started; an update uses the next batch of finished episodes, with their recorded
probabilities in the ratio, and drops episodes more than two updates old. The policy is saved
after every update (policy.npz), with a log of returns (train_log.csv).
"""
from __future__ import annotations

import argparse
import csv
import os
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path

import numpy as np

FLOOR = 1e-8
TRAIN_FIDS = [3, 4, 5, 6, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24]
SETTINGS = [(5, 1500, 0.0), (5, 1500, 0.01), (5, 1500, 1.0), (10, 300, 0.01)]  # (dim, budget, beta)
HIDDEN = 64


def episode(args):
    """One training campaign with the given policy weights; returns its decisions and rewards."""
    weights, version, fid, setting, instance, seed = args
    warnings.filterwarnings("ignore")
    from .baselines import OptimizerExhausted, make_solver
    from .baselines.rldas import RLDAS, Policy
    from .tasks import BBOBTask, Spec
    dim, budget, beta = setting
    t0 = time.time()
    task = BBOBTask(f"f{fid}", Spec(fid, dim, budget, "", "", beta), seed=instance - 1)
    noisy = beta > 0
    opt = RLDAS(task.bounds, lambda arm: make_solver(arm, task.bounds, seed, budget, noisy), seed=seed,
                budget=budget, noisy=noisy, policy=Policy(weights, rng=np.random.default_rng(seed)))
    best_y, regret, L = np.inf, np.inf, []
    for _ in range(budget):
        try:
            X = opt.ask(1)
        except OptimizerExhausted:
            break
        ev = task.evaluate(X[0])
        opt.tell(X, [ev.y])
        if ev.y < best_y:
            best_y, regret = ev.y, ev.y_true - task.f_opt
        L.append(np.log10(max(regret, FLOOR)))
    L = np.array(L + [L[-1]] * (budget - len(L)))
    decs = opt.decisions
    if not decs:
        return dict(version=version, n=0, secs=time.time() - t0)
    L0 = L[decs[0]["after"] - 1]
    ends = [d["after"] for d in decs[1:]] + [budget]
    rewards = [float(np.sum(L0 - L[d["after"]:e]) / budget) for d, e in zip(decs, ends)]
    return dict(version=version, n=len(decs), secs=time.time() - t0, fid=fid, setting=setting,
                X=np.array([d["features"] for d in decs]), mask=np.array([d["mask"] for d in decs]),
                a=np.array([d["action"] for d in decs]), logp=np.array([d["logp"] for d in decs]),
                r=np.array(rewards), final=float(L[-1]), arms=np.bincount([d["action"] for d in decs],
                                                                          minlength=5).tolist())


class Nets:
    def __init__(self, n_in, n_out, seed=0):
        import torch
        torch.manual_seed(seed)
        nn = torch.nn

        def mlp(k):
            return nn.Sequential(nn.Linear(n_in, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
                                 nn.Linear(HIDDEN, k))
        self.torch = torch
        self.actor, self.critic = mlp(n_out), mlp(1)
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)  # start near uniform over arms
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=3e-4)

    def weights(self):
        a = self.actor
        return {"W1": a[0].weight.detach().numpy().T.copy(), "b1": a[0].bias.detach().numpy().copy(),
                "W2": a[2].weight.detach().numpy().T.copy(), "b2": a[2].bias.detach().numpy().copy(),
                "W3": a[4].weight.detach().numpy().T.copy(), "b3": a[4].bias.detach().numpy().copy()}

    def update(self, eps, clip=0.2, epochs=4, minibatch=256, ent=0.01, lam=0.95):
        torch = self.torch
        X = torch.tensor(np.concatenate([e["X"] for e in eps]), dtype=torch.float32)
        M = torch.tensor(np.concatenate([e["mask"] for e in eps]))
        A = torch.tensor(np.concatenate([e["a"] for e in eps]))
        LP = torch.tensor(np.concatenate([e["logp"] for e in eps]), dtype=torch.float32)
        with torch.no_grad():
            V = self.critic(X).squeeze(-1).numpy()
        adv, ret, i = [], [], 0
        for e in eps:  # GAE per episode, gamma 1, value 0 after the last decision
            v = V[i:i + e["n"]]
            i += e["n"]
            nxt = np.append(v[1:], 0.0)
            delta = e["r"] + nxt - v
            g, out = 0.0, np.zeros(e["n"])
            for t in reversed(range(e["n"])):
                g = delta[t] + lam * g
                out[t] = g
            adv.append(out)
            ret.append(out + v)
        ADV = torch.tensor(np.concatenate(adv), dtype=torch.float32)
        RET = torch.tensor(np.concatenate(ret), dtype=torch.float32)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        n, stats = len(A), []
        for _ in range(epochs):
            for idx in torch.randperm(n).split(minibatch):
                logits = self.actor(X[idx]).masked_fill(~M[idx], -1e9)
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(A[idx]) - LP[idx])
                pg = -torch.min(ratio * ADV[idx], ratio.clamp(1 - clip, 1 + clip) * ADV[idx]).mean()
                vl = ((self.critic(X[idx]).squeeze(-1) - RET[idx]) ** 2).mean()
                loss = pg + 0.5 * vl - ent * dist.entropy().mean()
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 0.5)
                self.opt.step()
                stats.append((pg.item(), vl.item(), dist.entropy().mean().item()))
        return np.mean(stats, axis=0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, default=Path("benchmark/runs/rldas"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--episodes", type=int, default=2000, help="stop after this many episodes")
    p.add_argument("--hours", type=float, default=20.0, help="or after this much wall time")
    p.add_argument("--batch", type=int, default=0, help="episodes per update (default: --workers)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    os.environ.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    import torch
    torch.set_num_threads(1)
    from .baselines.rldas import N_ARMS, N_FEATURES
    a.out.mkdir(parents=True, exist_ok=True)
    nets, rng = Nets(N_FEATURES, N_ARMS, a.seed), np.random.default_rng(a.seed)
    batch, version, done, t0 = a.batch or a.workers, 0, 0, time.time()
    np.savez(a.out / "policy.npz", **nets.weights())
    log = open(a.out / "train_log.csv", "a", newline="")
    w = csv.writer(log)
    if log.tell() == 0:
        w.writerow(["update", "episodes", "hours", "mean_return", "mean_final_log10_regret", "arm_share",
                    "pg_loss", "v_loss", "entropy", "dropped"])

    def job():
        return (nets.weights(), version, int(rng.choice(TRAIN_FIDS)), SETTINGS[rng.integers(len(SETTINGS))],
                int(rng.integers(101, 100000)), int(rng.integers(2 ** 31)))

    buf, dropped = [], 0
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn"), max_tasks_per_child=10) as ex:
        running = {ex.submit(episode, job()) for _ in range(a.workers)}
        while running:
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                e = f.result()
                done += 1
                if e["n"] and version - e["version"] <= 2:
                    buf.append(e)
                elif e["n"]:
                    dropped += 1
                if done + len(running) < a.episodes and time.time() - t0 < a.hours * 3600:
                    running.add(ex.submit(episode, job()))
            if len(buf) >= batch:
                stats = nets.update(buf)
                version += 1
                np.savez(a.out / "policy.npz", **nets.weights())
                np.savez(a.out / f"policy_{version:04d}.npz", **nets.weights())
                share = np.sum([e["arms"] for e in buf], axis=0)
                w.writerow([version, done, round((time.time() - t0) / 3600, 3),
                            round(float(np.mean([e["r"].sum() for e in buf])), 4),
                            round(float(np.mean([e["final"] for e in buf])), 3),
                            " ".join(f"{s / share.sum():.2f}" for s in share), *np.round(stats, 4), dropped])
                log.flush()
                print(f"update {version}: {done} episodes, {(time.time() - t0) / 3600:.2f} h, return "
                      f"{np.mean([e['r'].sum() for e in buf]):.3f}, arms {share.tolist()}", flush=True)
                buf, dropped = [], 0
    print(f"done: {done} episodes, {version} updates, {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
