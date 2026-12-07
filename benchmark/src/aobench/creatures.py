"""Locomotion tasks: tune the brain of a simulated creature so that it runs.

The creature is MuJoCo's HalfCheetah (Gymnasium `HalfCheetah-v5`), a planar two-legged runner
with six actuated joints. Its brain is a central pattern generator: one oscillator per joint,
all at a shared frequency, so the torque on joint j at time t is

    a_j(t) = clip(offset_j + amplitude_j * sin(2 pi (frequency t + phase_j)), -1, 1)

19 parameters: the frequency, then amplitude, phase and offset per joint. A measurement is one
standard episode (1000 steps of 0.05 s, i.e. 50 simulated seconds), scored with the environment's
own reward: forward velocity minus 0.1 * sum(a^2) per step, summed. The episode's start state is
fixed per seed, so the measurement is deterministic.

Reference points on the same episode: a still cheetah scores about 0 and random torques about -300.
Deep RL with a closed-loop network reaches roughly 1500-3000 (PPO) and 10000+ (SAC) after a
million steps, i.e. about 1000 episodes; this brain is open-loop and has 19 numbers.

Two information modes:
- `cheetah`: the agent is told what the creature is, what each joint and parameter means, and how
  the score is computed; variables carry their physical names and ranges.
- `cheetah_blind`: 19 variables x0..x18 in [-5, 5], mapped linearly onto the same ranges inside
  the task; the objective is y and nothing is said about it.

The harness minimizes internally (y = -reward); the agent maximizes the reward it is shown.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

JOINTS = [("bthigh", "back thigh (hip)"), ("bshin", "back shin (knee)"), ("bfoot", "back foot (ankle)"),
          ("fthigh", "front thigh (hip)"), ("fshin", "front shin (knee)"), ("ffoot", "front foot (ankle)")]
STEPS = 1000


def _variables():
    """(name, low, high, meaning) for every parameter, in vector order."""
    out = [("frequency", 0.25, 4.0, "oscillation frequency shared by all joints (Hz)")]
    for j, what in JOINTS:
        out += [(f"{j}_amplitude", 0.0, 1.0, f"{what}: torque amplitude (actuator range is -1..1)"),
                (f"{j}_phase", 0.0, 1.0, f"{what}: phase offset, as a fraction of one cycle"),
                (f"{j}_offset", -1.0, 1.0, f"{what}: constant torque added to the oscillation")]
    return out


VARIABLES = _variables()
LOW = np.array([v[1] for v in VARIABLES])
HIGH = np.array([v[2] for v in VARIABLES])


@dataclass(frozen=True)
class CreatureSpec:
    env: str
    budget: int = 2000
    parallel: int = 1
    beta: float = 0.0  # deterministic: the start state is fixed per seed
    dim: int = len(VARIABLES)


@dataclass(frozen=True)
class Evaluation:
    y: float
    y_true: float
    elapsed: float = 0.0


CREATURES = {"cheetah": CreatureSpec("HalfCheetah-v5")}


def actions(params, steps: int = STEPS, dt: float = 0.05) -> np.ndarray:
    """The open-loop torque sequence (steps, 6) a parameter vector (physical units) produces."""
    p = np.asarray(params, dtype=float)
    f, rest = p[0], p[1:].reshape(len(JOINTS), 3)
    amp, phase, off = rest[:, 0], rest[:, 1], rest[:, 2]
    t = np.arange(steps)[:, None] * dt
    return np.clip(off + amp * np.sin(2 * np.pi * (f * t + phase)), -1.0, 1.0)


_LOCAL = threading.local()


def _env(env_id: str):
    """One environment per id per thread: making one is slow and MuJoCo warns each time, and one
    simulation must never be stepped by two threads (the agent harness runs campaigns as threads)."""
    import gymnasium as gym

    envs = _LOCAL.__dict__.setdefault("envs", {})
    if env_id not in envs:
        envs[env_id] = gym.make(env_id)
    return envs[env_id]


def rollout(env_id: str, params, seed: int, trace: bool = False):
    """Run one episode. Returns (total reward, poses if trace else None, final x position).

    A pose is the body in the plane it moves in: an array (bodies, 3) of x0, z0, x1, z1 and radius per
    capsule, the segment between its two end-cap centres (aobench.creature_video draws these).
    """
    env = _env(env_id)
    env.reset(seed=seed)
    model, data = env.unwrapped.model, env.unwrapped.data
    capsules = np.flatnonzero(model.geom_type == 3)  # mjGEOM_CAPSULE: every body part
    acts = actions(params, dt=env.unwrapped.dt)
    total, poses = 0.0, []
    for a in acts:
        _, r, term, trunc, _ = env.step(a)
        total += float(r)
        if trace:
            centre = data.geom_xpos[capsules]
            axis = data.geom_xmat[capsules].reshape(-1, 3, 3)[:, :, 2]  # a capsule lies along its local z
            half = model.geom_size[capsules, 1:2]
            p0, p1 = centre - axis * half, centre + axis * half
            poses.append(np.column_stack([p0[:, 0], p0[:, 2], p1[:, 0], p1[:, 2], model.geom_size[capsules, 0]]))
        if term or trunc:
            break
    return total, (poses if trace else None), float(data.qpos[0])


class CreatureTask:
    def __init__(self, key: str, seed: int = 0):
        self.blind = key.endswith("_blind")
        self.spec = CREATURES[key.removesuffix("_blind")]
        self.name, self.seed, self.dim = key, int(seed), self.spec.dim
        self.columns = [f"x{i}" for i in range(self.dim)] if self.blind else [v[0] for v in VARIABLES]
        self.objective = "y" if self.blind else "reward"
        # What the baselines (aobench.run) see: the anonymous box, as on every BBOB task.
        self.bounds = np.array([[-5.0, 5.0]] * self.dim)
        # No known optimum: regret is measured from a nominal ceiling, so it is only a shifted reward.
        self.f_opt = -20000.0

    # ---- parameter mapping -----------------------------------------------------------------------
    def physical(self, x) -> np.ndarray:
        """A point of the box [-5, 5]^d onto the parameters' own ranges."""
        u = (np.asarray(x, dtype=float) + 5.0) / 10.0
        return LOW + np.clip(u, 0.0, 1.0) * (HIGH - LOW)

    def reward(self, params) -> float:
        return rollout(self.spec.env, params, seed=self.seed)[0]

    # ---- the baselines' interface ----------------------------------------------------------------
    def evaluate(self, x) -> Evaluation:
        t0 = time.perf_counter()
        y = -self.reward(self.physical(x))
        return Evaluation(y, y, time.perf_counter() - t0)

    # ---- the agent harness's interface -----------------------------------------------------------
    def evaluate_row(self, row: dict) -> Evaluation:
        v = np.array([float(row[c]) for c in self.columns])
        params = self.physical(v) if self.blind else np.clip(v, LOW, HIGH)
        t0 = time.perf_counter()
        y = -self.reward(params)
        return Evaluation(y, y, time.perf_counter() - t0)

    def shown(self, y: float) -> float:
        return -y

    def problem_yaml(self) -> str:
        if self.blind:
            lines = ["name: problem", "objective: {name: y, direction: maximize}", "variables:"]
            lines += [f"  - {{name: x{i}, type: continuous, low: -5, high: 5}}" for i in range(self.dim)]
        else:
            lines = ["name: problem", "objective: {name: reward, direction: maximize}", "variables:"]
            lines += [f"  - {{name: {n}, type: continuous, low: {lo}, high: {hi}}}" for n, lo, hi, _ in VARIABLES]
        lines += ["noise: {present: false, replicates_allowed: false}",
                  f"budget: {self.spec.budget}", f"parallel: {self.spec.parallel}", f"seed: {self.seed}"]
        return "\n".join(lines) + "\n"

    def files(self) -> dict[str, str]:
        return {}

    def problem_md(self) -> str:
        b = self.spec.budget
        rules = ("The objective is deterministic: the same point always gives the same value.\n\n"
                 f"Each measurement takes well under a second and is made one at a time. The budget is {b} "
                 "measurements, with no earlier data. The result is the highest "
                 f"`{self.objective}` measured.\n")
        if self.blind:
            return (f"# Problem\n\nMaximize `y`, a black-box function of {self.dim} continuous variables "
                    f"`x0`..`x{self.dim - 1}`, each in [-5, 5].\n\nThe objective's identity is withheld: "
                    "there is no domain knowledge about it.\n\n## Rules\n\n" + rules)
        joints = "\n".join(f"- `{j}`: {what}" for j, what in JOINTS)
        params = "\n".join(f"- `{n}` in [{lo}, {hi}]: {about}" for n, lo, hi, about in VARIABLES)
        return f"""# Problem

Make a simulated creature run forward as far and as fast as possible, by tuning its brain.

## The creature

MuJoCo's HalfCheetah (Gymnasium `HalfCheetah-v5`): a planar two-legged runner (a torso with a back
leg and a front leg) that moves in the vertical x-z plane under gravity, on flat ground. It has six
actuated joints, each driven by a torque in [-1, 1]:

{joints}

## The brain

An open-loop central pattern generator: one oscillator per joint, all at one shared frequency. The
torque on joint j at time t (seconds) is

    a_j(t) = clip(offset_j + amplitude_j * sin(2 pi (frequency * t + phase_j)), -1, 1)

The brain does not sense the body: the same torques are played whatever happens.

## Variables

{params}

## The score

One measurement is one episode of 1000 control steps of 0.05 s (50 simulated seconds) from a fixed
start, with the environment's own reward summed over the steps: per step, the forward velocity of the
torso (m/s) minus 0.1 times the sum of squared torques. Standing still scores about 0; random torques
score about -300. The episode never ends early, even if the creature flips over.

## Rules

""" + rules
