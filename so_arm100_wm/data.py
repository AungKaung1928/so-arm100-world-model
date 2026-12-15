"""Transitions (s, a, s') from so-arm100-sim: scripted expert plus Gaussian exploration noise.

State s = [arm qpos (6), arm qvel * QVEL_SCALE (6), commanded joint target (6)] = 18.
The commanded target is in the state because the PD servo tracks it: without it the
next qpos is not a function of (qpos, qvel, action).
Action a = the env's delta action in [-1, 1]^6.
"""
import numpy as np
from so_arm100_sim import ArmEnv
from so_arm100_sim.env import QVEL_SCALE
from so_arm100_sim.expert import ScriptedExpert

STATE_DIM, ACT_DIM = 18, 6


def arm_state(env):
    q = env.data.qpos[env._qpos_i]
    dq = env.data.qvel[env._qvel_i] * QVEL_SCALE
    return np.concatenate([q, dq, env.joint_target()]).astype(np.float64)


def collect(task="pick_place:red", episodes=10, seed=0, noise=0.3, physics=None):
    """Return dict S, A, S1 (float64) and ep (episode index per row). Deterministic in seed."""
    env = ArmEnv(task, obs_mode="proprio", action_mode="delta", seed=seed,
                 physics=physics, terminate_on_success=False)
    rng = np.random.default_rng(seed + 10_000)
    S, A, S1, ep = [], [], [], []
    for e in range(episodes):
        env.reset(seed=seed * 1000 + e)
        expert = ScriptedExpert(env, seed=seed * 1000 + e)
        done = False
        while not done:
            s = arm_state(env)
            a = np.clip(expert.act() + rng.normal(0.0, noise, ACT_DIM), -1.0, 1.0)
            _, _, done, _ = env.step(a)
            S.append(s); A.append(a); S1.append(arm_state(env)); ep.append(e)
    env.close()
    return {"S": np.array(S), "A": np.array(A), "S1": np.array(S1), "ep": np.array(ep)}
